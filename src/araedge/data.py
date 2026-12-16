"""Token stores, row indices and packed token-budget batches.

Token store (written by scripts/tokenize_corpus.py), one directory per corpus:
    shard_00000.bin      uint16 token ids of all documents, end to end (no special tokens)
    shard_00000.idx.npy  int64 document offsets into the .bin, length n_docs + 1
    meta.json

Rows file (written by scripts/build_rows.py): a numpy structured array, one entry per training
row = a document or a chunk of one, with fields (store, shard, start, length). A row becomes
[CLS] tokens [SEP] at batch time. rows.json next to it lists the store directories.

Batches are packed: rows are taken in a seeded per-epoch permutation (rank r takes every
world-th row) and concatenated until the micro-batch token budget is reached. The iterator state
(epoch, cursor) is saved in checkpoints for exact resume.
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch

ROW_DTYPE = np.dtype([("store", "<u2"), ("shard", "<u4"), ("start", "<i8"), ("length", "<u4")])


# ----------------------------------------------------------------------------- stores
class TokenStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.bins = sorted(self.path.glob("shard_*.bin"))
        if not self.bins:
            raise FileNotFoundError(f"no shards in {self.path}")
        self._mm: dict[int, np.memmap] = {}

    def doc_offsets(self, shard: int) -> np.ndarray:
        return np.load(self.bins[shard].with_suffix(".idx.npy"))

    def tokens(self, shard: int) -> np.memmap:
        if shard not in self._mm:
            self._mm[shard] = np.memmap(self.bins[shard], dtype=np.uint16, mode="r")
        return self._mm[shard]

    def __len__(self):
        return len(self.bins)


def rows_for_shard(offsets: np.ndarray, max_len: int, min_len: int, store_id: int, shard: int) -> np.ndarray:
    """Documents -> rows of at most max_len-2 content tokens (overflow cascade).

    A document that fits is one row (if >= min_len tokens). A longer one is split into
    consecutive full chunks; the last partial chunk is kept only if >= half a chunk.
    """
    cap = max_len - 2
    starts, lens = offsets[:-1], np.diff(offsets)
    short = (lens <= cap) & (lens >= min_len)
    rows = [np.stack([starts[short], lens[short]], 1)]
    long_ = lens > cap
    if long_.any():
        ls, ll = starts[long_], lens[long_]
        n_full = ll // cap
        rep = np.repeat(np.arange(ls.size), n_full)
        k = np.arange(rep.size) - np.repeat(np.cumsum(n_full) - n_full, n_full)
        rows.append(np.stack([ls[rep] + k * cap, np.full(rep.size, cap)], 1))
        rem = ll - n_full * cap
        keep = rem >= cap // 2
        rows.append(np.stack([ls[keep] + n_full[keep] * cap, rem[keep]], 1))
    r = np.concatenate(rows) if rows else np.zeros((0, 2), dtype=np.int64)
    out = np.empty(len(r), dtype=ROW_DTYPE)
    out["store"], out["shard"], out["start"], out["length"] = store_id, shard, r[:, 0], r[:, 1]
    return out


def share_fractions(tokens: list[int], shares: list[float | None]) -> list[float]:
    """Subsampling fraction per source so that sources with a target `share` make up that share of the total.

    Sources without a share are kept whole. If a source has fewer tokens than its target, it is kept whole
    (fraction 1.0) and its share ends up lower than asked.
    """
    fixed = sum(t for t, s in zip(tokens, shares) if s is None)
    total_share = sum(s for s in shares if s is not None)
    if not 0 <= total_share < 1:
        raise ValueError(f"shares must sum to < 1, got {total_share}")
    if fixed == 0 and total_share > 0:
        raise ValueError("`share` needs at least one source without a share")
    grand = fixed / (1.0 - total_share)
    return [1.0 if s is None else min(1.0, s * grand / max(1, t)) for t, s in zip(tokens, shares)]


def load_rows(path: str | Path):
    path = Path(path)
    rows = np.load(path, mmap_mode="r")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return rows, [TokenStore(p) for p in meta["stores"]], meta


def chunk_cu_seqlens(lengths: np.ndarray, chunk: int) -> np.ndarray:
    """Boundaries that split every sequence into independent segments of <= chunk tokens
    (block-diagonal generator attention on long rows)."""
    segs = []
    for n in lengths.tolist():
        q, r = divmod(int(n), chunk)
        segs.extend([chunk] * q + ([r] if r else []))
    return np.concatenate([[0], np.cumsum(segs)]).astype(np.int32)


# ----------------------------------------------------------------------------- batches
class PackedBatches:
    """Infinite iterator of packed micro-batches for one rank."""

    def __init__(self, rows_path: str | Path | None, *, cls_id: int, sep_id: int, rank: int = 0, world: int = 1,
                 micro_tokens: int = 160_000, seed: int = 0, gen_chunk: int = 0, state: dict | None = None,
                 synthetic: dict | None = None):
        self.cls, self.sep = cls_id, sep_id
        self.rank, self.world = rank, world
        self.micro_tokens, self.seed, self.gen_chunk = micro_tokens, seed, gen_chunk
        self.synthetic = synthetic
        if synthetic is None:
            self.rows, self.stores, _ = load_rows(rows_path)
            self.n_rows = len(self.rows)
        self.epoch = int((state or {}).get("epoch", 0))
        self.cursor = int((state or {}).get("cursor", 0))
        self._mine = None

    def state(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor}

    def _order(self) -> np.ndarray:
        if self._mine is None:
            perm = np.random.default_rng(self.seed + 1000 * self.epoch).permutation(self.n_rows)
            self._mine = perm[self.rank :: self.world].astype(np.int64)
        return self._mine

    def _row_tokens(self, row) -> np.ndarray:
        toks = self.stores[row["store"]].tokens(int(row["shard"]))
        s = int(row["start"])
        return toks[s : s + int(row["length"])]

    def _synthetic_seqs(self):
        cfg = self.synthetic
        rng = np.random.default_rng(self.seed + 7919 * self.rank + self.cursor)
        seqs, total = [], 0
        while True:
            n = int(rng.integers(cfg.get("min_len", 64), cfg.get("max_len", 510) + 1))
            if total + n + 2 > self.micro_tokens and seqs:
                break
            seqs.append(rng.integers(cfg.get("n_special", 5), cfg["vocab_size"], n).astype(np.int64))
            total += n + 2
        self.cursor += 1
        return seqs

    def _real_seqs(self):
        order = self._order()
        seqs, total = [], 0
        while True:
            if self.cursor >= len(order):
                self.epoch += 1
                self.cursor = 0
                self._mine = None
                order = self._order()
            row = self.rows[order[self.cursor]]
            n = int(row["length"]) + 2
            if total + n > self.micro_tokens and seqs:
                break
            seqs.append(self._row_tokens(row).astype(np.int64))
            total += n
            self.cursor += 1
        return seqs

    def next_batch(self) -> dict:
        seqs = self._synthetic_seqs() if self.synthetic is not None else self._real_seqs()
        lens = np.array([len(s) + 2 for s in seqs], dtype=np.int64)
        ids = np.empty(int(lens.sum()), dtype=np.int64)
        cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
        for s, a in zip(seqs, cu[:-1]):
            ids[a] = self.cls
            ids[a + 1 : a + 1 + len(s)] = s
            ids[a + 1 + len(s)] = self.sep
        gen_cu = chunk_cu_seqlens(lens, self.gen_chunk) if self.gen_chunk else cu
        gen_max = int(min(lens.max(), self.gen_chunk)) if self.gen_chunk else int(lens.max())
        return {
            "input_ids": torch.from_numpy(ids),
            "cu_seqlens": torch.from_numpy(cu),
            "max_seqlen": int(lens.max()),
            "gen_cu_seqlens": torch.from_numpy(gen_cu),
            "gen_max_seqlen": gen_max,
            "n_tokens": int(lens.sum()),
            "state": self.state(),
        }


class Prefetcher:
    """Builds batches in a background thread and moves them to the device."""

    def __init__(self, source: PackedBatches, device: torch.device, depth: int = 4):
        self.source, self.device = source, device
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop:
            b = self.source.next_batch()
            if self.device.type == "cuda":
                for k in ("input_ids", "cu_seqlens", "gen_cu_seqlens"):
                    b[k] = b[k].pin_memory()
            self.q.put(b)

    def next(self) -> dict:
        b = self.q.get()
        for k in ("input_ids", "cu_seqlens", "gen_cu_seqlens"):
            b[k] = b[k].to(self.device, non_blocking=True)
        return b

    def close(self):
        self._stop = True
