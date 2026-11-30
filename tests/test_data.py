import json

import numpy as np

from araedge.data import PackedBatches, chunk_cu_seqlens, rows_for_shard
from araedge.optim import wsd_factor


def test_rows_overflow_cascade():
    lens = np.array([5, 510, 511, 1020 + 300, 1020 + 200, 3])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    rows = rows_for_shard(offsets, max_len=512, min_len=4, store_id=0, shard=0)
    # short docs first, then full chunks of long docs, then kept remainders (>= 255)
    assert sorted(rows["length"].tolist()) == sorted([5, 510, 510, 510, 510, 510, 510, 300])
    starts = set(rows["start"].tolist())
    assert offsets[3] + 1020 in starts      # remainder of the 1320-token doc
    assert offsets[4] + 1020 not in starts  # remainder 200 < 255 dropped
    assert offsets[5] not in starts         # 3 tokens < min_len


def test_chunk_cu_seqlens():
    assert chunk_cu_seqlens(np.array([5, 12, 4]), 4).tolist() == [0, 4, 5, 9, 13, 17, 21]


def _store(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    np.arange(10, 10 + 5000, dtype=np.uint16).tofile(store / "shard_00000.bin")
    offs = np.concatenate([[0], np.cumsum(np.full(50, 100))]).astype(np.int64)
    np.save(store / "shard_00000.idx.npy", offs)
    np.save(tmp_path / "rows.npy", rows_for_shard(offs, 512, 1, 0, 0))
    (tmp_path / "rows.json").write_text(json.dumps({"stores": [str(store)]}))
    return tmp_path / "rows.npy"


def test_packed_batches_exact_resume(tmp_path):
    rows = _store(tmp_path)
    kw = dict(cls_id=1, sep_id=2, micro_tokens=500, seed=3)
    a = PackedBatches(rows, **kw)
    batches = [a.next_batch() for _ in range(15)]  # crosses an epoch boundary (50 rows, 4/batch)
    b = PackedBatches(rows, state=batches[6]["state"], **kw)
    for ref in batches[7:]:
        assert np.array_equal(b.next_batch()["input_ids"].numpy(), ref["input_ids"].numpy())
    first = batches[0]
    cu, ids = first["cu_seqlens"].numpy(), first["input_ids"].numpy()
    assert (ids[cu[:-1]] == 1).all() and (ids[cu[1:] - 1] == 2).all()
    assert first["n_tokens"] <= 500


def test_ranks_see_disjoint_rows(tmp_path):
    rows = _store(tmp_path)
    seen = []
    for r in range(2):
        # 25 rows x 102 tokens per rank per epoch; stay inside one epoch
        pb = PackedBatches(rows, cls_id=1, sep_id=2, micro_tokens=2_000, seed=3, rank=r, world=2)
        ids = pb.next_batch()["input_ids"].numpy()
        seen.append(set(ids[ids >= 10].tolist()))
    assert not (seen[0] & seen[1])


def test_wsd():
    f = lambda s: wsd_factor(s, 100, 0.1, 0.5, 0.4, 0.1)
    assert abs(f(0) - 0.1) < 1e-9 and f(9) == 1.0 and f(59) == 1.0
    assert abs(f(100) - 0.1) < 1e-9 and 0.1 < f(80) < 1.0
