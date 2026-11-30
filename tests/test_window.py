import collections

import torch

from araedge.window import chunked_cross_entropy, sample_windows


def _packed(lengths):
    pos = torch.cat([torch.arange(n) for n in lengths])
    slen = torch.cat([torch.full((n,), n) for n in lengths])
    valid = (pos > 0) & (pos < slen - 1)
    offs = [0]
    for n in lengths[:-1]:
        offs.append(offs[-1] + n)
    starts = torch.cat([torch.full((n,), s) for n, s in zip(lengths, offs)])
    return pos, slen, valid, starts


def test_windows_strictly_contain_target_and_stay_in_sequence():
    lengths = [3, 5, 14, 40, 200]
    pos, slen, valid, starts = _packed(lengths)
    idx = torch.arange(pos.numel())
    for _ in range(20):
        ok, l, r, alpha = sample_windows(pos, slen, valid)
        o = ok
        assert (l[o] < idx[o]).all() and (idx[o] < r[o]).all()  # strictly inside
        assert (l[o] >= starts[o]).all() and (r[o] <= starts[o] + slen[o] - 1).all()  # same sequence
        w = r - l + 1
        assert ((w[o] >= 3) & (w[o] <= 12)).all()
        assert torch.allclose(alpha[o], (idx[o] - l[o]).float() / (w[o] - 1).float())
    assert ok[valid].all()  # every interior token gets a window


def test_window_distribution_matches_bruteforce():
    """Width uniform over feasible widths, then offset uniform over feasible offsets."""
    n, i, N = 9, 2, 200_000
    pos, slen, valid = torch.full((N,), i), torch.full((N,), n), torch.ones(N, dtype=torch.bool)
    ok, l, r, _ = sample_windows(pos, slen, valid)
    idx = torch.arange(N)
    got = collections.Counter(zip((r - l + 1).tolist(), (idx - l).tolist()))
    a, b = i, n - 1 - i
    widths = [w for w in range(3, 13) if w <= a + b + 1]
    expected = {}
    for w in widths:
        ks = [k for k in range(1, w - 1) if k <= a and w - 1 - k <= b]
        for k in ks:
            expected[(w, k)] = 1 / len(widths) / len(ks)
    assert set(got) == set(expected)
    for key, p in expected.items():
        assert abs(got[key] / N - p) < 0.01, (key, got[key] / N, p)


def test_chunked_ce_matches_full():
    torch.manual_seed(0)
    z = torch.randn(1000, 16, requires_grad=True)
    w = torch.randn(50, 16, requires_grad=True)
    b = torch.randn(50, requires_grad=True)
    y = torch.randint(0, 50, (1000,))
    full = torch.nn.functional.cross_entropy(z @ w.T + b, y)
    assert torch.allclose(full, chunked_cross_entropy(z, w, b, y, chunk=128), atol=1e-5)
    g1 = torch.autograd.grad(full, [z, w, b])
    g2 = torch.autograd.grad(chunked_cross_entropy(z, w, b, y, chunk=128), [z, w, b])
    for x1, x2 in zip(g1, g2):
        assert torch.allclose(x1, x2, atol=1e-5)
