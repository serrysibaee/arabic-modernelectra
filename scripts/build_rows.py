"""Build the row index for a training phase from one or more token stores.

    python scripts/build_rows.py --spec configs/data/phase1.yaml

Spec (YAML):
    out: data/rows/phase1.npy
    seed: 0
    sources:
      - store: data/tok/matched
        max_len: 512          # rows hold at most max_len-2 tokens + [CLS]/[SEP]
        min_len: 32           # drop shorter documents
        shards: "0:48"        # which store shards: slice "a:b[:step]" or list "1,5,9" (default: all)
        fraction: 1.0         # random subsample of the resulting rows
        share: 0.2            # OR: subsample so this source is ~20% of the phase's tokens
        optional: true        # skip (with a note) if the store does not exist
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from araedge.config import select  # noqa: E402
from araedge.data import ROW_DTYPE, TokenStore, rows_for_shard, share_fractions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
args = ap.parse_args()
spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
rng = np.random.default_rng(spec.get("seed", 0))


def n_tokens(rows) -> int:
    return int(rows["length"].sum()) + 2 * len(rows)


stores: list[str] = []
built = []  # (src, rows, n_shards)
for src in spec["sources"]:
    path = str(Path(src["store"]))
    if not (Path(path) / "meta.json").exists():
        if src.get("optional"):
            print(f"[skip] optional store {path} not found")
            continue
        sys.exit(f"store {path} not found (run scripts/tokenize_corpus.py first)")
    if path not in stores:
        stores.append(path)
    sid = stores.index(path)
    store = TokenStore(path)
    shard_ids = select(list(range(len(store))), src.get("shards"))
    rows = np.concatenate([rows_for_shard(store.doc_offsets(s), int(src["max_len"]), int(src.get("min_len", 1)), sid, s)
                           for s in shard_ids]) if shard_ids else np.zeros(0, ROW_DTYPE)
    frac = float(src.get("fraction", 1.0))
    if frac < 1.0:
        rows = rows[rng.random(len(rows)) < frac]
    built.append((src, rows, len(shard_ids)))

# `share` targets are resolved after every source is known
fracs = share_fractions([n_tokens(r) for _, r, _ in built], [s.get("share") for s, _, _ in built])
parts, report = [], []
for (src, rows, n_shards), f in zip(built, fracs):
    available = n_tokens(rows)
    if f < 1.0:
        rows = rows[rng.random(len(rows)) < f]
    toks = n_tokens(rows)
    rec = {"store": str(Path(src["store"])), "shards": n_shards, "max_len": src["max_len"], "rows": len(rows),
           "tokens": toks, "mean_len": round(toks / max(1, len(rows)), 1)}
    if src.get("share") is not None:
        rec.update({"share_target": src["share"], "used_of_available": round(toks / max(1, available), 3)})
    report.append(rec)
    parts.append(rows)

rows = np.concatenate(parts) if parts else np.zeros(0, ROW_DTYPE)
total = sum(r["tokens"] for r in report)
for r in report:
    r["token_share"] = round(r["tokens"] / max(1, total), 3)
    print(r, flush=True)
out = Path(spec["out"])
out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, rows)
out.with_suffix(".json").write_text(json.dumps({"stores": stores, "sources": report, "rows": len(rows),
                                                "tokens": total}, indent=1), encoding="utf-8")
print(f"{len(rows):,} rows, {total / 1e9:.2f}B tokens (incl. [CLS]/[SEP]) -> {out}")
