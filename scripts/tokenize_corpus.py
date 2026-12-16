"""Tokenize parquet files into a token store (one uint16 shard per input file; resumable).

    # Phase-1 corpus: AraMix matched
    python scripts/tokenize_corpus.py --inputs "data/raw/aramix/data/consensus/*.parquet" \
        --tokenizer tokenizer/araedge-64k --out data/tok/matched --workers 32

    # Phase-2 long documents from AraMix minhash_deduped (>= ~2k tokens, optionally PDFs only)
    python scripts/tokenize_corpus.py --inputs "data/raw/aramix/data/minhash_deduped/*.parquet" \
        --tokenizer tokenizer/araedge-64k --out data/tok/long --min-chars 6000 --workers 32
"""
import argparse
import glob
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True, help="glob of parquet files (** allowed)")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--text-column", default="text")
ap.add_argument("--min-chars", type=int, default=0, help="keep docs with at least this many characters")
ap.add_argument("--max-chars", type=int, default=0, help="0 = no limit")
ap.add_argument("--sources", default="", help="comma-separated substrings; keep docs whose `source` matches one")
ap.add_argument("--min-score", type=float, default=None, help="keep docs with mmbert_score >= this (minhash subset)")
ap.add_argument("--batch-rows", type=int, default=2000)
args = ap.parse_args()

OUT = Path(args.out)
SP = None


def _init():
    global SP
    SP = spm.SentencePieceProcessor(model_file=str(Path(args.tokenizer) / "spm.model"))


def _keep(text, source, score) -> bool:
    if not text or len(text) < args.min_chars:
        return False
    if args.max_chars and len(text) > args.max_chars:
        return False
    if args.sources:
        s = str(source).lower()
        if not any(x.strip().lower() in s for x in args.sources.split(",")):
            return False
    if args.min_score is not None and (score is None or score < args.min_score):
        return False
    return True


def work(job):
    i, path = job
    bin_path = OUT / f"shard_{i:05d}.bin"
    idx_path = OUT / f"shard_{i:05d}.idx.npy"
    src_path = OUT / f"shard_{i:05d}.src"  # which input file this shard came from (guards against stale caches)
    if bin_path.exists() and idx_path.exists():
        if src_path.exists() and src_path.read_text(encoding="utf-8") != Path(path).name:
            raise RuntimeError(f"{bin_path} was made from {src_path.read_text(encoding='utf-8')}, not {Path(path).name}: "
                             f"the input file list changed. Delete {OUT} and re-run.")
        offs = np.load(idx_path)
        return i, len(offs) - 1, int(offs[-1]), True
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = [args.text_column] + [c for c in ("source", "mmbert_score") if c in names]
    lengths, n_tok = [], 0
    tmp = bin_path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        for batch in pf.iter_batches(columns=cols, batch_size=args.batch_rows):
            d = batch.to_pydict()
            texts = d[args.text_column]
            srcs = d.get("source", [None] * len(texts))
            scores = d.get("mmbert_score", [None] * len(texts))
            keep = [t for t, s, sc in zip(texts, srcs, scores) if _keep(t, s, sc)]
            if not keep:
                continue
            for ids in SP.encode(keep):
                if not ids:
                    continue
                np.asarray(ids, dtype=np.uint16).tofile(f)
                lengths.append(len(ids))
                n_tok += len(ids)
    offs = np.concatenate([[0], np.cumsum(np.asarray(lengths, dtype=np.int64))])
    np.save(idx_path, offs)
    src_path.write_text(Path(path).name, encoding="utf-8")
    tmp.replace(bin_path)
    return i, len(lengths), n_tok, False


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    meta_tok = json.loads((Path(args.tokenizer) / "meta.json").read_text(encoding="utf-8"))
    assert meta_tok["vocab_size"] <= 65535
    files = sorted(glob.glob(args.inputs, recursive=True))
    assert files, f"no files match {args.inputs}"
    t0, docs, toks = time.time(), 0, 0
    with Pool(max(1, min(args.workers, len(files))), initializer=_init) as pool:
        for i, n_docs, n_tok, cached in pool.imap_unordered(work, list(enumerate(files))):
            docs += n_docs
            toks += n_tok
            print(f"shard {i:05d}: {n_docs:,} docs {n_tok / 1e6:,.1f}M tok{' (cached)' if cached else ''} | "
                  f"total {toks / 1e9:.2f}B tok, {time.time() - t0:,.0f}s", flush=True)
    meta = {"inputs": args.inputs, "files": files, "tokenizer": args.tokenizer, "docs": docs, "tokens": toks,
            "filters": {k: getattr(args, k) for k in ("min_chars", "max_chars", "sources", "min_score")}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"done: {docs:,} docs, {toks / 1e9:.2f}B tokens -> {OUT}")
