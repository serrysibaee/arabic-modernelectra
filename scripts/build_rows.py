"""Build the row index for a training phase from one or more token stores.

    python scripts/build_rows.py --spec configs/data/phase1.yaml

Spec (YAML):
    out: data/rows/phase1.npy
    seed: 0
    sources:
      - store: data/tok/matched
        max_len: 512          # rows hold at most max_len-2 tokens + [CLS]/[SEP]
        min_len: 32           # drop shorter documents
        shards: "0:48"        # slice over the store's shards (keep the rest for Phase 2 / validation)
        fraction: 1.0         # random subsample of the resulting rows
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from araedge.data import ROW_DTYPE, TokenStore, rows_for_shard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
args = ap.parse_args()
spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
rng = np.random.default_rng(spec.get("seed", 0))

stores: list[str] = []
parts, report = [], []
for src in spec["sources"]:
    path = str(Path(src["store"]))
    if path not in stores:
        stores.append(path)
    sid = stores.index(path)
    store = TokenStore(path)
    a, _, b = str(src.get("shards", ":")).partition(":")
    shard_ids = list(range(len(store)))[slice(int(a) if a else None, int(b) if b else None)]
    rows = np.concatenate([rows_for_shard(store.doc_offsets(s), int(src["max_len"]), int(src.get("min_len", 1)), sid, s)
                           for s in shard_ids]) if shard_ids else np.zeros(0, ROW_DTYPE)
    frac = float(src.get("fraction", 1.0))
    if frac < 1.0:
        rows = rows[rng.random(len(rows)) < frac]
    toks = int(rows["length"].sum()) + 2 * len(rows)
    report.append({"store": path, "shards": len(shard_ids), "max_len": src["max_len"], "rows": len(rows),
                   "tokens": toks, "mean_len": round(toks / max(1, len(rows)), 1)})
    print(report[-1], flush=True)
    parts.append(rows)

rows = np.concatenate(parts)
out = Path(spec["out"])
out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, rows)
total = sum(r["tokens"] for r in report)
for r in report:
    r["token_share"] = round(r["tokens"] / max(1, total), 3)
out.with_suffix(".json").write_text(json.dumps({"stores": stores, "sources": report, "rows": len(rows),
                                                "tokens": total}, indent=1), encoding="utf-8")
print(f"{len(rows):,} rows, {total / 1e9:.2f}B tokens (incl. [CLS]/[SEP]) -> {out}")
