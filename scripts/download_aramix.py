"""Download (a slice of) an AraMix subset from the Hugging Face Hub.

    python scripts/download_aramix.py --subset matched                       # all 50 shards, ~81 GB
    python scripts/download_aramix.py --subset minhash_deduped --shards 0:60 # long-document pool
"""
import argparse

from huggingface_hub import HfApi, snapshot_download

REPO = "AdaMLLab/AraMix"
FOLDERS = {"matched": "consensus", "minhash_deduped": "minhash_deduped", "sentence_deduped": "sentence_deduped"}

ap = argparse.ArgumentParser()
ap.add_argument("--subset", choices=list(FOLDERS), default="matched")
ap.add_argument("--shards", default=":", help="python slice over the sorted shard list, e.g. 0:10")
ap.add_argument("--out", default="data/raw/aramix")
ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()

folder = FOLDERS[args.subset]
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
               if f.startswith(f"data/{folder}/") and f.endswith(".parquet"))
a, _, b = args.shards.partition(":")
sel = files[slice(int(a) if a else None, int(b) if b else None)]
print(f"{args.subset}: downloading {len(sel)} of {len(files)} shards -> {args.out}/data/{folder}/")
snapshot_download(REPO, repo_type="dataset", allow_patterns=sel, local_dir=args.out, max_workers=args.workers)
print("done")
