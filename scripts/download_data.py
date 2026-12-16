"""Download parquet shards of a pre-training source from the Hugging Face Hub.

    python scripts/download_data.py --list
    python scripts/download_data.py aramix-hq --shards 0:179:4 --exclude 1:179:60 --out data/raw/hq
    python scripts/download_data.py aramix-hq --shards 1:179:60 --out data/raw/hq_heldout
    python scripts/download_data.py finepdfs-edu-ar --out data/raw/pdfedu
    python scripts/download_data.py aramix-matched --out data/raw/aramix --dry-run

--shards / --exclude index the repo's sorted parquet list: a slice "a:b[:step]" or a list "1,61,121".
AraMix-HQ shards are sorted by source (shard 0 is all ArabicWeb24, shard 178 all HPLT), so take a *stepped*
slice to keep the source mix. Files keep their repo paths under --out; downloads resume if interrupted.
Set HF_TOKEN to avoid anonymous rate limits.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from araedge.config import select  # noqa: E402

PRESETS = {  # name: (repo, folder inside the repo, note)
    "aramix-hq": ("AdaMLLab/AraMix-HQ", "", "179 shards, 101 GB, 53.7M docs; mmBERT quality-filtered AraMix-MinHash"),
    "aramix-matched": ("AdaMLLab/AraMix", "data/consensus", "50 shards, 81 GB, 47.9M docs in 2+ source datasets"),
    "aramix-minhash": ("AdaMLLab/AraMix", "data/minhash_deduped", "179 shards, 265 GB, 179M docs"),
    "finepdfs-edu-ar": ("HuggingFaceFW/finepdfs-edu", "data/arb_Arab/train", "8 shards, 7.6 GB, 172k long educational PDFs"),
    "wikipedia-ar": ("wikimedia/wikipedia", "20231101.ar", "7 shards, 1.3 GB, 1.22M articles"),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("source", nargs="?", choices=list(PRESETS))
ap.add_argument("--shards", default=":", help='slice or list over the sorted shard list, e.g. "0:179:4"')
ap.add_argument("--exclude", default="", help='shards to leave out (e.g. held-out shards), same syntax')
ap.add_argument("--out", default=None, help="target dir (default data/raw/<source>)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--dry-run", action="store_true", help="only print the selected files")
ap.add_argument("--list", action="store_true", help="list the presets")
args = ap.parse_args()

if args.list or not args.source:
    for k, (repo, folder, note) in PRESETS.items():
        print(f"{k:16s} {repo}/{folder:22s} {note}")
    sys.exit(0)

repo, folder, _ = PRESETS[args.source]
prefix = f"{folder}/" if folder else ""
api = HfApi()
files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
               if f.startswith(prefix) and f.endswith(".parquet") and "/" not in f[len(prefix):])
assert files, f"no parquet files under {repo}/{prefix}"
excluded = set(select(files, args.exclude)) if args.exclude else set()
sel = [f for f in select(files, args.shards) if f not in excluded]
out = args.out or f"data/raw/{args.source}"

gb = 0.0
try:  # sizes are only informative
    gb = sum(getattr(p, "size", 0) or 0 for p in api.get_paths_info(repo, sel, repo_type="dataset")) / 1e9
except Exception:
    pass
print(f"{args.source}: {len(sel)} of {len(files)} shards ({gb:.1f} GB) -> {out}/{prefix}")
for f in sel if len(sel) <= 6 else sel[:3] + ["..."] + sel[-3:]:
    print("   ", f)
if args.dry_run:
    sys.exit(0)
snapshot_download(repo, repo_type="dataset", allow_patterns=sel, local_dir=out, max_workers=args.workers)
print("done")
