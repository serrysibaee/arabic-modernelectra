"""Embedding evaluation on MTEB's Arabic text tasks.

    python scripts/eval_embed.py --models main --mode contrastive     # one mMARCO-ar pass, then MTEB (the plan's protocol)
    python scripts/eval_embed.py --models ablation --mode raw         # mean-pooled backbone, no training (a probe)
    python scripts/eval_embed.py --models AraEdge-M-HQ --mteb long --max-seq-length 8192

contrastive: InfoNCE on N (query, positive, BM25 negative) triples of Arabic mMARCO with in-batch negatives, the same
             settings for every model; the tuned model is kept in runs/eval_contrastive/<model>.
raw:         mean pooling over the last layer of the pre-trained encoder.
Results: results/mteb/<mode>/<model>/scores.json (+ MTEB's own cache next to it, so re-runs only add missing tasks).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import torch
import transformers

from araedge.evaluation.embedding import (mteb_task_names, prepare_mmarco, run_mteb, to_sentence_transformer,
                                          train_contrastive)
from araedge.evaluation.models import resolve

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--models", default="main")
ap.add_argument("--mode", choices=["contrastive", "raw"], default="contrastive")
ap.add_argument("--mteb", default="default", help="default | long | all | comma-separated MTEB task names")
ap.add_argument("--train-examples", type=int, default=500_000, help="mMARCO-ar triples for the contrastive pass")
ap.add_argument("--train-data", default=None, help="(query, positive, negative) parquet; default data/eval/mmarco_ar_<N>.parquet")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--temperature", type=float, default=0.05)
ap.add_argument("--max-seq-length", type=int, default=512, help="encoder length limit during MTEB")
ap.add_argument("--encode-batch-size", type=int, default=128)
ap.add_argument("--out", default="results/mteb")
ap.add_argument("--model-registry", default="configs/eval/models.yaml")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
transformers.logging.set_verbosity_error()  # new-head notices on every run; missing encoder weights still raise

device = torch.device(args.device)
models = resolve(args.models, args.model_registry)
tasks = mteb_task_names(args.mteb)
print(f"[embed] {len(models)} model(s), mode {args.mode}, {len(tasks)} MTEB task(s), device {device}", flush=True)


def log(msg):
    print(msg, flush=True)


data = None
if args.mode == "contrastive":
    data = Path(args.train_data or f"data/eval/mmarco_ar_{args.train_examples // 1000}k.parquet")
    prepare_mmarco(data, args.train_examples, log=log)

failures = []
for m in models:
    out = Path(args.out) / args.mode / m["name"]
    try:
        if args.mode == "contrastive":
            st_dir = Path("runs/eval_contrastive") / m["name"]
            if not (st_dir / "modules.json").exists():
                log(f"== {m['name']}: contrastive pass on {data}")
            train_contrastive(m["path"], data, st_dir, device, lr=args.lr, batch_size=args.batch_size,
                              temperature=args.temperature, log=log)
            from sentence_transformers import SentenceTransformer

            st = SentenceTransformer(str(st_dir), device=str(device))
        else:
            st = to_sentence_transformer(m["path"], None)
            st.to(device)
        st.max_seq_length = args.max_seq_length
        log(f"== {m['name']}: MTEB ({len(tasks)} tasks)")
        res = run_mteb(st, tasks, out / "cache", batch_size=args.encode_batch_size, log=log)
        scores_file = out / "scores.json"
        old = json.loads(scores_file.read_text(encoding="utf-8")) if scores_file.exists() else {}
        old.update(res)
        out.mkdir(parents=True, exist_ok=True)
        scores_file.write_text(json.dumps({k: old[k] for k in sorted(old)}, indent=1), encoding="utf-8")
        for k in tasks:
            if k in res:
                log(f"   {k:45s} {res[k]['mean']:.4f}")
        lost = [k for k in tasks if k not in res]
        if lost:
            failures.append((m["name"], lost))
            log(f"   no score for: {lost}")
        del st
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        failures.append((m["name"], "all"))
        log(f"[FAILED] {m['name']}\n{traceback.format_exc()}")

if failures:
    log(f"[embed] incomplete: {failures}")
    sys.exit(1)
log("[embed] all done. Summary table: python scripts/eval_report.py")
