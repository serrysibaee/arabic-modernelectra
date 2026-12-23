"""Sentence-embedding evaluation: one contrastive pass on Arabic mMARCO, then MTEB's Arabic text tasks.

prepare_mmarco      sample (query, positive, hard negative) triples from mMARCO-ar (Bonifacio et al., 2021)
train_contrastive   mean-pooled InfoNCE with in-batch and hard negatives -> a SentenceTransformer folder
mean_pooling_model  the same pooling on an un-tuned backbone ("raw" mode, a probe of the pre-trained states)
run_mteb            MTEB tasks, Arabic subsets only -> {task: {subset: main_score}}
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MMARCO_REPO = "unicamp-dl/mmarco"
MMARCO_REVISION = "6d039c4638c0ba3e46a9cb7b498b145e7edc6230"
MMARCO_FILES = {"collection": "data/google/collections/arabic_collection.tsv",
                "queries": "data/google/queries/train/arabic_queries.train.tsv",
                "triples": "data/triples.train.ids.small.tsv"}

# Arabic text tasks of MTEB (mteb 2.x names); multilingual tasks are cut to their Arabic-only subsets.
# Left out: MrTidy / MIRACLRetrieval / WebFAQ (millions of documents), mMARCO (the training data) and image/audio tasks.
MTEB_TASKS = {
    "STS": ["STS17", "STS22.v2"],
    "PairClassification": ["XNLI", "ArEntail"],
    "Classification": ["AJGT.v2", "HotelReviewSentimentClassification.v2", "OnlineStoreReviewSentimentClassification.v2",
                       "RestaurantReviewSentimentClassification.v2", "TweetEmotionClassification.v2",
                       "TweetSarcasmClassification.v2", "MassiveIntentClassification", "MassiveScenarioClassification",
                       "MultilingualSentimentClassification", "TweetSentimentClassification", "MultiHateClassification"],
    "Reranking": ["NamaaMrTydiReranking", "MIRACLReranking"],
    "Retrieval": ["SadeemQuestionRetrieval.v2", "XPQARetrieval", "MLQARetrieval", "MintakaRetrieval", "PublicHealthQA",
                  "MIRACLRetrievalHardNegatives.v2"],
}
MTEB_LONG = {"LongRetrieval": ["MultiLongDocRetrieval"]}  # MLDR-ar, documents of thousands of tokens


def mteb_task_names(suite="default") -> list[str]:
    groups = {**MTEB_TASKS, **MTEB_LONG} if suite == "all" else MTEB_LONG if suite == "long" else MTEB_TASKS
    if suite not in ("default", "long", "all"):
        return [t.strip() for t in suite.split(",") if t.strip()]
    return [t for names in groups.values() for t in names]


def task_type(name: str) -> str:
    for g, names in {**MTEB_TASKS, **MTEB_LONG}.items():
        if name in names:
            return g
    return "Other"


# ----------------------------------------------------------------------------- training data
def prepare_mmarco(out: Path, n: int, seed: int = 0, cache_dir=None, log=print) -> Path:
    """Sample n triples from mMARCO's small training triples and write (query, positive, negative) parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = Path(out)
    if out.exists():
        return out
    get = {k: hf_hub_download(MMARCO_REPO, f, repo_type="dataset", revision=MMARCO_REVISION, cache_dir=cache_dir)
           for k, f in MMARCO_FILES.items()}
    with open(get["triples"], "rb") as f:
        total = sum(1 for _ in f)
    log(f"[mmarco] sampling {n:,} of {total:,} training triples")
    rng = random.Random(seed)
    pick = sorted(rng.sample(range(total), min(n, total)))
    trip, j = [], 0
    with open(get["triples"], encoding="utf-8") as f:
        for i, line in enumerate(f):
            if j < len(pick) and i == pick[j]:
                a, b, c = line.split("\t")
                trip.append((int(a), int(b), int(c)))
                j += 1
    rng.shuffle(trip)
    qids = {q for q, _, _ in trip}
    pids = {p for _, a, b in trip for p in (a, b)}
    queries, passages = {}, {}
    with open(get["queries"], encoding="utf-8") as f:
        for line in f:
            i, _, t = line.rstrip("\n").partition("\t")
            if int(i) in qids:
                queries[int(i)] = t
    log(f"[mmarco] reading {len(pids):,} passages from the Arabic collection")
    with open(get["collection"], encoding="utf-8") as f:
        for line in f:
            i, _, t = line.rstrip("\n").partition("\t")
            if int(i) in pids:
                passages[int(i)] = t
    rows = [(queries[q], passages[a], passages[b]) for q, a, b in trip if q in queries and a in passages and b in passages]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.table({"query": [r[0] for r in rows], "positive": [r[1] for r in rows],
                             "negative": [r[2] for r in rows]}), tmp)
    tmp.replace(out)
    log(f"[mmarco] wrote {len(rows):,} triples -> {out}")
    return out


# ----------------------------------------------------------------------------- models
def mean_pool(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-6)


def to_sentence_transformer(model_dir, out_dir, max_seq_length=512):
    from sentence_transformers import SentenceTransformer, models

    tr = models.Transformer(str(model_dir), max_seq_length=max_seq_length)
    dim = (getattr(tr, "get_embedding_dimension", None) or tr.get_word_embedding_dimension)()  # renamed in ST 5.7
    pool = models.Pooling(dim, pooling_mode="mean")
    st = SentenceTransformer(modules=[tr, pool])
    if out_dir is not None:
        st.save(str(out_dir))
    return st


def train_contrastive(model_path, data: Path, out_dir: Path, device, lr=5e-5, batch_size=128, epochs=1,
                      max_query=64, max_passage=256, temperature=0.05, warmup=0.05, seed=0, log=print) -> Path:
    """InfoNCE over [positives; hard negatives] of the batch, mean pooling, cosine similarity / temperature."""
    import pyarrow.parquet as pq
    from transformers import AutoModel, AutoTokenizer

    out_dir = Path(out_dir)
    if (out_dir / "modules.json").exists():
        return out_dir
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device)
    t = pq.read_table(data).to_pydict()
    q, p, n = t["query"], t["positive"], t["negative"]
    steps = epochs * (len(q) // batch_size)
    warm = max(1, int(warmup * steps))
    decay = [x for k, x in model.named_parameters() if x.ndim >= 2 and "norm" not in k.lower()]
    rest = [x for k, x in model.named_parameters() if not (x.ndim >= 2 and "norm" not in k.lower())]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.999), eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and torch.cuda.is_bf16_supported()
           else torch.autocast("cpu", enabled=False))

    def embed(texts, max_len):
        b = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        return F.normalize(mean_pool(model(**b).last_hidden_state.float(), b["attention_mask"]), dim=-1)

    model.train()
    rng = np.random.default_rng(seed)
    step, t0, run_loss = 0, time.time(), 0.0
    for _ in range(epochs):
        perm = rng.permutation(len(q))
        for s in range(len(q) // batch_size):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            with amp:
                eq = embed([q[i] for i in idx], max_query)
                ed = embed([p[i] for i in idx] + [n[i] for i in idx], max_passage)
                logits = eq @ ed.T / temperature
                loss = F.cross_entropy(logits.float(), torch.arange(len(idx), device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += float(loss.detach())
            if step % 200 == 0 or step == steps:
                log(f"   step {step}/{steps}  loss {run_loss / min(200, step % 200 or 200):.4f}  "
                    f"({(time.time() - t0) / step:.2f}s/step)")
                run_loss = 0.0
    hf_dir = out_dir / "hf"
    model.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)
    (out_dir / "contrastive.json").write_text(json.dumps(
        {"base": str(model_path), "data": str(data), "examples": len(q), "steps": steps, "lr": lr,
         "batch_size": batch_size, "temperature": temperature, "max_query": max_query, "max_passage": max_passage,
         "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    to_sentence_transformer(hf_dir, out_dir)
    import shutil

    shutil.rmtree(hf_dir)  # the SentenceTransformer folder holds its own copy of the weights
    return out_dir


# ----------------------------------------------------------------------------- MTEB
def run_mteb(st_model, task_names, cache_dir: Path, batch_size=128, log=print) -> dict:
    """Run MTEB; returns {task: {"type", "scores": {subset: main_score}, "mean"}}. Results are cached per model
    in cache_dir, so a re-run only evaluates missing tasks."""
    import mteb

    tasks = mteb.get_tasks(tasks=task_names, languages=["ara"], exclusive_language_filter=True)
    found = {t.metadata.name for t in tasks}
    missing = [t for t in task_names if t not in found]
    if missing:
        log(f"[mteb] not available in this mteb version (skipped): {missing}")
    res = mteb.evaluate(st_model, tasks, cache=mteb.ResultCache(str(cache_dir)), encode_kwargs={"batch_size": batch_size},
                        show_progress_bar=False, raise_error=False)
    out = {}
    for tr in res.task_results:
        split = "test" if "test" in tr.scores else next(iter(tr.scores), None)  # MTEB reports test when it exists
        scores = {it["hf_subset"]: float(it["main_score"]) for it in tr.scores.get(split, [])}
        if scores:
            out[tr.task_name] = {"type": task_type(tr.task_name), "split": split, "scores": scores,
                                 "mean": float(np.mean(list(scores.values())))}
    return out
