"""Fine-tuning suite: LR sweep at seed 0, more seeds at the best LR, test score at the best dev epoch.

    python scripts/eval_finetune.py --models main --tasks default
    python scripts/eval_finetune.py --models ablation --tasks quick --seeds 1
    python scripts/eval_finetune.py --models export/AraEdge-M-HQ --tasks xnli,anercorp --lrs 5e-5,1e-4

Results: results/finetune/<model>/<task>/{lr<lr>_seed<s>.json, summary.json}. Finished runs are skipped on re-run.
A model or task that fails is reported and skipped; the others still run.
"""
import argparse
import json
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import torch
import transformers

from araedge.evaluation.finetune import evaluate_task
from araedge.evaluation.models import resolve
from araedge.evaluation.tasks import load_registry, load_task, select_tasks

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--models", default="main", help="set name (configs/eval/models.yaml), names, paths or Hub ids")
ap.add_argument("--tasks", default="default", help="suite name or comma-separated task names (configs/eval/tasks.yaml)")
ap.add_argument("--lrs", default="2e-5,5e-5,1e-4,2e-4", help="learning rates swept at seed 0")
ap.add_argument("--seeds", type=int, default=3, help="seeds at the best LR (including the sweep's seed 0)")
ap.add_argument("--epochs", type=int, default=None, help="override every task's epoch count")
ap.add_argument("--max-train", type=int, default=None, help="cap the training examples of every task")
ap.add_argument("--out", default="results/finetune")
ap.add_argument("--registry", default="configs/eval/tasks.yaml")
ap.add_argument("--model-registry", default="configs/eval/models.yaml")
ap.add_argument("--data-cache", default=None, help="Hugging Face cache for the task datasets (default: HF_HOME)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
transformers.logging.set_verbosity_error()  # new-head notices on every run; missing encoder weights still raise

lrs = [float(x) for x in args.lrs.split(",")]
tasks, suites = load_registry(args.registry)
names = select_tasks(args.tasks, tasks, suites)
models = resolve(args.models, args.model_registry)
device = torch.device(args.device)
print(f"[eval] {len(models)} model(s) x {len(names)} task(s), lrs {lrs}, {args.seeds} seed(s), device {device}", flush=True)


def log(msg):
    print(msg, flush=True)


data_cache = {}
failures = []
for m in models:
    mdir = Path(args.out) / m["name"]
    mdir.mkdir(parents=True, exist_ok=True)
    info_file = mdir / "model.json"
    if not info_file.exists():
        try:
            from transformers import AutoModel

            enc = AutoModel.from_pretrained(m["path"])
            n = sum(p.numel() for p in enc.parameters())
            info_file.write_text(json.dumps({**m, "params": n, "type": enc.config.model_type}, indent=1), encoding="utf-8")
            del enc
        except Exception as e:  # reported again (with the traceback) by the first task
            log(f"[eval] cannot load {m['name']} ({m['path']}): {e}")
    for name in names:
        t = tasks[name]
        if args.epochs or args.max_train:
            t = replace(t, epochs=args.epochs or t.epochs, max_train=args.max_train or t.max_train)
        summary = mdir / name / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text(encoding="utf-8"))
            if s.get("lrs") == lrs and s.get("seeds") == args.seeds:
                log(f"[done] {m['name']} / {name}: {s['metric']} {s['test_mean']:.4f} +- {s['test_std']:.4f}")
                continue
        try:
            if name not in data_cache:
                data_cache[name] = load_task(t, args.data_cache)
            data, labels, info = data_cache[name]
            t0 = time.time()
            s = evaluate_task(m["path"], m["name"], t, data, labels, info, lrs, args.seeds, mdir / name, device, log)
            log(f"[done] {m['name']} / {name}: {s['metric']} {s['test_mean']:.4f} +- {s['test_std']:.4f} "
                f"(lr {s['best_lr']:g}, {time.time() - t0:.0f}s)")
        except Exception:
            failures.append((m["name"], name))
            log(f"[FAILED] {m['name']} / {name}\n{traceback.format_exc()}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

if failures:
    log(f"[eval] {len(failures)} failure(s): {failures}")
    sys.exit(1)
log("[eval] all done. Summary table: python scripts/eval_report.py")
