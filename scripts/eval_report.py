"""Collect results/ into tables: results/report.md (+ one CSV per table).

    python scripts/eval_report.py                  # everything found under results/
    python scripts/eval_report.py --models main    # only these models, in this order

Fine-tuning: test score (x100) at the best dev epoch, mean +- std over seeds, then the group and overall averages.
Embeddings: MTEB main scores (x100) per task, averaged within each task type; "Avg" is the mean of the type averages.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from araedge.evaluation.embedding import MTEB_LONG, MTEB_TASKS
from araedge.evaluation.models import resolve
from araedge.evaluation.tasks import load_registry

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", default="results")
ap.add_argument("--models", default=None, help="restrict to (and order by) a model set / list")
ap.add_argument("--out", default=None, help="default: <results>/report.md")
args = ap.parse_args()

root = Path(args.results)
out_md = Path(args.out or root / "report.md")
tasks, suites = load_registry()
order = [m["name"] for m in resolve(args.models)] if args.models else None


def fmt(x, std=None):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" + (f" ± {100 * std:.1f}" if std is not None else "")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sort_models(names):
    if order:
        return [n for n in order if n in names]
    return sorted(names)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


lines = ["# AraEdge downstream evaluation", ""]

# ----------------------------------------------------------------------------- fine-tuning
ft = defaultdict(dict)
params = {}
for s in sorted((root / "finetune").glob("*/*/summary.json")):
    d = json.loads(s.read_text(encoding="utf-8"))
    ft[d["model"]][d["task"]] = d
for m in (root / "finetune").glob("*/model.json"):
    d = json.loads(m.read_text(encoding="utf-8"))
    params[m.parent.name] = d.get("params")
if ft:
    names = [t for t in tasks if any(t in v for v in ft.values())]
    groups = []
    for t in names:
        if tasks[t].group not in groups:
            groups.append(tasks[t].group)
    header = ["Model", "Params"] + names + [f"{g} avg" for g in groups] + ["Avg"]
    lines += ["## Fine-tuning (test, best dev epoch, mean ± std over seeds)", "",
              "Metrics: " + ", ".join(f"{t} = {tasks[t].metric}" + (f" on {tasks[t].f1_labels}" if tasks[t].f1_labels else "")
                                      for t in names), "",
              "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows = []
    for mname in sort_models(list(ft)):
        r = ft[mname]
        vals = [r[t]["test_mean"] if t in r else None for t in names]
        gavg = [mean([r[t]["test_mean"] for t in names if t in r and tasks[t].group == g])
                if all(t in r for t in names if tasks[t].group == g) else None for g in groups]
        avg = mean(vals) if all(v is not None for v in vals) else None
        p = (f"{params[mname] / 1e6:.0f}M" if params[mname] >= 1e7 else f"{params[mname] / 1e6:.1f}M") if params.get(mname) else "–"
        cells = [mname, p] + [fmt(r[t]["test_mean"], r[t]["test_std"]) if t in r else "–" for t in names] \
            + [fmt(g) for g in gavg] + [fmt(avg)]
        lines.append("| " + " | ".join(cells) + " |")
        rows.append([mname, params.get(mname)] + vals + gavg + [avg])
    write_csv(out_md.with_name("finetune.csv"), header, rows)
    lines += ["", "Averages are shown only when every task of the group has a result.", ""]

# ----------------------------------------------------------------------------- MTEB
all_types = {**MTEB_TASKS, **MTEB_LONG}
for mode in ("contrastive", "raw"):
    files = sorted((root / "mteb" / mode).glob("*/scores.json"))
    if not files:
        continue
    res = {f.parent.name: json.loads(f.read_text(encoding="utf-8")) for f in files}
    types = [t for t in all_types if any(n in r for r in res.values() for n in all_types[t])]
    title = ("after one contrastive pass on mMARCO-ar" if mode == "contrastive"
             else "mean-pooled pre-trained encoder, no training")
    header = ["Model"] + types + ["Avg"]
    lines += [f"## MTEB Arabic, {mode} ({title})", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows, detail = [], []
    for mname in sort_models(list(res)):
        r = res[mname]
        tav = []
        for t in types:
            got = [r[n]["mean"] for n in all_types[t] if n in r]
            tav.append(mean(got) if len(got) == len([n for n in all_types[t] if any(n in x for x in res.values())]) else None)
        avg = mean(tav) if all(v is not None for v in tav) else None
        lines.append("| " + " | ".join([mname] + [fmt(v) for v in tav] + [fmt(avg)]) + " |")
        rows.append([mname] + tav + [avg])
        detail.append([mname] + [r[n]["mean"] if n in r else None for t in types for n in all_types[t]])
    write_csv(out_md.with_name(f"mteb_{mode}.csv"), header, rows)
    write_csv(out_md.with_name(f"mteb_{mode}_tasks.csv"), ["Model"] + [n for t in types for n in all_types[t]], detail)
    lines += ["", f"Per-task scores: mteb_{mode}_tasks.csv", ""]

if len(lines) == 2:
    lines.append("No results yet under " + str(root))
out_md.parent.mkdir(parents=True, exist_ok=True)
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n-> {out_md}")
