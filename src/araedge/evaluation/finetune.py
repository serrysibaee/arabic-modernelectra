"""Fine-tune a Hugging Face encoder on one task.

Protocol (same for every model, following the Ettin/GLUE practice in the plan):
  1. LR sweep at seed 0; the dev score of the best epoch picks the LR.
  2. The remaining seeds are run at that LR.
  3. Each run reports the test score of its best dev epoch; the summary gives mean and std over seeds.
Heads come from AutoModelForSequenceClassification / AutoModelForTokenClassification, so each architecture uses its
standard head. AdamW, linear warm-up (10%) and decay, bf16 autocast on GPU, dynamic padding.
"""
from __future__ import annotations

import bisect
import inspect
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics as M
from .tasks import Task

# missing weights that match this were not in the checkpoint at all (a broken model, not just a new head)
ENCODER_KEY = re.compile(r"(embeddings|encoder\.|layers?\.\d)")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    if not tok.is_fast:
        raise RuntimeError(f"{model_path}: needs a fast tokenizer (offsets are used for word alignment)")
    return tok


def load_model(model_path, task: Task, label_names):
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification

    if task.kind == "ner":
        cls = AutoModelForTokenClassification
        kw = dict(num_labels=len(label_names), id2label=dict(enumerate(label_names)),
                  label2id={n: i for i, n in enumerate(label_names)})
    elif task.kind == "regression":
        cls, kw = AutoModelForSequenceClassification, dict(num_labels=1, problem_type="regression")
    elif task.kind == "multilabel":
        cls, kw = AutoModelForSequenceClassification, dict(num_labels=len(label_names),
                                                           problem_type="multi_label_classification")
    else:
        cls, kw = AutoModelForSequenceClassification, dict(num_labels=len(label_names),
                                                           problem_type="single_label_classification")
    model, info = cls.from_pretrained(model_path, output_loading_info=True, **kw)
    missing = [k for k in info["missing_keys"] if ENCODER_KEY.search(k)]
    if missing:
        raise RuntimeError(f"{model_path}: encoder weights missing from the checkpoint, e.g. {missing[:4]}")
    return model


# ----------------------------------------------------------------------------- features
def n_special_tokens(tok) -> int:
    return len(tok("a")["input_ids"]) - len(tok("a", add_special_tokens=False)["input_ids"])


def token_words(offsets, spans) -> list[int]:
    """Word index of each token (by character overlap), -1 for special tokens and bare separators."""
    starts = [s for s, _ in spans]
    out = []
    for s, e in offsets:
        w = -1
        if e > s:
            j = bisect.bisect_right(starts, s) - 1
            for k in (j, j + 1):  # a token may start on the space before its word
                if 0 <= k < len(spans) and s < spans[k][1] and e > spans[k][0]:
                    w = k
                    break
        out.append(w)
    return out


def _spans(words):
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return spans


def _tokens_per_word(tok, words) -> list[int]:
    """Tokens each word costs inside the sentence; bare separator tokens ("▁", "Ġ") count for the next word."""
    tw = token_words(tok(" ".join(words), add_special_tokens=False, return_offsets_mapping=True,
                         verbose=False)["offset_mapping"],
                     _spans(words))
    per, pending = [0] * len(words), 0
    for w in tw:
        if w < 0:
            pending += 1
        else:
            per[w] += 1 + pending
            pending = 0
    if words:
        per[-1] += pending
    return per


def _ner_feature(tok, words, tags, max_len):
    enc = tok(" ".join(words), truncation=True, max_length=max_len, return_offsets_mapping=True)
    tw = token_words(enc.pop("offset_mapping"), _spans(words))
    labels, first = [-100] * len(tw), {}
    for t, w in enumerate(tw):
        if w >= 0 and w not in first:
            first[w] = t
            labels[t] = tags[w]
    f = {k: list(v) for k, v in enc.items()}
    f["labels"] = labels
    return f, first


def encode_ner(tok, examples, max_len) -> list[dict]:
    """Word-labelled sentences -> features; the first token of each word carries its tag. Sentences longer than
    max_len tokens are cut into word chunks that fit (a chunk that still overflows is halved), so every word that
    has a token is predicted."""
    budget = max(8, max_len - n_special_tokens(tok))
    feats = []
    for ei, ex in enumerate(examples):
        words, tags = ex["words"], ex["tags"]
        chunks, start, used = [], 0, 0
        for i, n in enumerate(_tokens_per_word(tok, words)):
            if used + n > budget and i > start:
                chunks.append((start, i))
                start, used = i, 0
            used += n
        chunks.append((start, len(words)))
        while chunks:
            a, b = chunks.pop(0)
            f, first = _ner_feature(tok, words[a:b], tags[a:b], max_len)
            if len(first) < b - a and len(f["input_ids"]) >= max_len and b - a > 1:  # truncated: split and retry
                mid = (a + b) // 2
                chunks[:0] = [(a, mid), (mid, b)]
                continue
            f["_ner"] = (ei, a, b - a, first)
            feats.append(f)
    return feats


def encode(tok, task: Task, examples) -> list[dict]:
    if task.kind == "ner":
        return encode_ner(tok, examples, task.max_len)
    texts = [e["text"] for e in examples]
    pairs = [e["text_pair"] for e in examples] if task.kind == "pair" else None
    enc = tok(texts, pairs, truncation=True, max_length=task.max_len)
    feats = []
    for i, e in enumerate(examples):
        f = {k: enc[k][i] for k in enc.keys()}
        f["labels"] = e["label"]
        feats.append(f)
    return feats


def collate(feats, pad_id, input_names):
    n = max(len(f["input_ids"]) for f in feats)
    batch = {}
    for k in input_names:
        if k not in feats[0]:
            continue
        fill = pad_id if k == "input_ids" else 0
        batch[k] = torch.tensor([f[k] + [fill] * (n - len(f[k])) for f in feats], dtype=torch.long)
    lab = [f["labels"] for f in feats]
    if isinstance(lab[0], list) and "_ner" in feats[0]:
        batch["labels"] = torch.tensor([x + [-100] * (n - len(x)) for x in lab], dtype=torch.long)
    elif isinstance(lab[0], list):
        batch["labels"] = torch.tensor(lab, dtype=torch.float)
    elif isinstance(lab[0], float):
        batch["labels"] = torch.tensor(lab, dtype=torch.float)
    else:
        batch["labels"] = torch.tensor(lab, dtype=torch.long)
    return batch


# ----------------------------------------------------------------------------- one run
def _autocast(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib

    return contextlib.nullcontext()


@torch.no_grad()
def predict(model, feats, task: Task, device, pad_id, input_names, batch_size=128):
    model.eval()
    order = sorted(range(len(feats)), key=lambda i: len(feats[i]["input_ids"]))
    outs = [None] * len(feats)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        b = collate([feats[i] for i in idx], pad_id, input_names)
        b.pop("labels")
        with _autocast(device):
            logits = model(**{k: v.to(device) for k, v in b.items()}).logits.float().cpu()
        for j, i in enumerate(idx):
            outs[i] = logits[j]
    return outs


def score(task: Task, label_names, examples, feats, outs) -> dict:
    if task.kind in ("single", "pair"):
        pred = [int(o.argmax()) for o in outs]
        return M.classification([e["label"] for e in examples], pred, label_names, task.f1_labels)
    if task.kind == "multilabel":
        pred = [(o.sigmoid() > 0.5).int().tolist() for o in outs]
        return M.multilabel([e["label"] for e in examples], pred)
    if task.kind == "regression":
        return M.regression([e["label"] for e in examples], [float(o[0]) for o in outs])
    pred = [[0] * len(e["words"]) for e in examples]  # 0 = "O" for words that got no token
    for f, o in zip(feats, outs):
        ei, a, _, first = f["_ner"]
        for w, t in first.items():
            pred[ei][a + w] = int(o[t].argmax())
    gold = [[label_names[t] for t in e["tags"]] for e in examples]
    return M.ner(gold, [[label_names[t] for t in p] for p in pred])


def train_and_eval(model_path, task: Task, data, feats, label_names, lr, seed, device, log=print) -> dict:
    set_seed(seed)
    tok_pad = feats["pad_id"]
    model = load_model(model_path, task, label_names).to(device)
    input_names = [k for k in ("input_ids", "attention_mask", "token_type_ids")
                   if k in inspect.signature(model.forward).parameters]
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "norm" not in n.lower()]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "norm" not in n.lower())]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.999), eps=1e-6)
    train = feats["train"]
    bs = task.batch_size
    steps_per_epoch = math.ceil(len(train) / bs)
    total = steps_per_epoch * task.epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    rng = np.random.default_rng(seed)
    best, history, diverged = None, [], False
    t0 = time.time()
    for epoch in range(1, task.epochs + 1):
        model.train()
        perm = rng.permutation(len(train))
        loss_sum = 0.0
        for s in range(steps_per_epoch):
            b = collate([train[i] for i in perm[s * bs:(s + 1) * bs]], tok_pad, input_names)
            b = {k: v.to(device) for k, v in b.items()}
            with _autocast(device):
                loss = model(**b).loss
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
        if diverged:
            log(f"   epoch {epoch}: loss is not finite, stopping this run")
            break
        dev = score(task, label_names, data["dev"], feats["dev"],
                    predict(model, feats["dev"], task, device, tok_pad, input_names))
        test = score(task, label_names, data["test"], feats["test"],
                     predict(model, feats["test"], task, device, tok_pad, input_names))
        history.append({"epoch": epoch, "train_loss": loss_sum / steps_per_epoch, "dev": dev, "test": test})
        log(f"   epoch {epoch}: loss {loss_sum / steps_per_epoch:.4f}  dev {task.metric} {dev[task.metric]:.4f}  "
            f"test {test[task.metric]:.4f}  ({time.time() - t0:.0f}s)")
        if best is None or dev[task.metric] > best["dev"][task.metric]:
            best = history[-1]
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if best is None:  # diverged in the first epoch
        nan = {task.metric: -1.0}
        best = {"epoch": 0, "dev": nan, "test": nan}
    return {"lr": lr, "seed": seed, "best_epoch": best["epoch"], "dev": best["dev"], "test": best["test"],
            "diverged": diverged, "history": history, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- protocol
def evaluate_task(model_path, model_name, task: Task, data, label_names, info, lrs, n_seeds, out_dir: Path, device,
                  log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(model_path)
    feats = {s: encode(tok, task, data[s]) for s in ("train", "dev", "test")}
    feats["pad_id"] = tok.pad_token_id if tok.pad_token_id is not None else 0
    n_trunc = sum(len(f["input_ids"]) >= task.max_len for f in feats["test"])

    def run(lr, seed):
        f = out_dir / f"lr{lr:g}_seed{seed}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        log(f"== {model_name} / {task.name}: lr {lr:g} seed {seed}")
        r = train_and_eval(model_path, task, data, feats, label_names, lr, seed, device, log)
        f.write_text(json.dumps(r, indent=1), encoding="utf-8")
        return r

    sweep = {lr: run(lr, 0) for lr in lrs}
    best_lr = max(lrs, key=lambda lr: sweep[lr]["dev"][task.metric])
    runs = [sweep[best_lr]] + [run(best_lr, s) for s in range(1, n_seeds)]
    test = np.array([r["test"][task.metric] for r in runs])
    summary = {
        "model": model_name, "model_path": str(model_path), "task": task.name, "group": task.group,
        "metric": task.metric, "best_lr": best_lr, "lrs": list(lrs), "seeds": len(runs),
        "test_mean": float(test.mean()), "test_std": float(test.std(ddof=1)) if len(test) > 1 else 0.0,
        "dev_mean": float(np.mean([r["dev"][task.metric] for r in runs])),
        "test_per_seed": test.tolist(),
        "test_all_metrics": {k: float(np.mean([r["test"].get(k, float("nan")) for r in runs]))
                             for k in max((r["test"] for r in runs), key=len)},
        "diverged_runs": sum(bool(r.get("diverged")) for r in runs),
        "sweep_dev": {f"{lr:g}": sweep[lr]["dev"][task.metric] for lr in lrs},
        "data": info, "test_truncated": n_trunc, "label_names": label_names,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
