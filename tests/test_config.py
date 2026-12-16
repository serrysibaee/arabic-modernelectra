import math

import pytest

from araedge.config import resolve_steps, select
from araedge.data import share_fractions


def test_select_slices_and_lists():
    items = list(range(179))
    assert select(items, None) == items and select(items, ":") == items
    assert select(items, "0:48") == list(range(48))
    hq = select(items, "0:179:4")
    assert len(hq) == 45 and hq[:3] == [0, 4, 8] and hq[-1] == 176
    held = select(items, "1:179:60")
    assert held == [1, 61, 121]
    assert not set(hq) & set(held)  # default AraMix-HQ main / held-out split never overlaps
    assert select(items, "1,61,121") == [1, 61, 121]
    assert select(items, "48:") == list(range(48, 179))
    with pytest.raises(ValueError):
        select(items, "1:2:3:4")


def test_resolve_steps_token_budget():
    d = {"micro_batch_tokens": 160000}
    assert resolve_steps({"steps": 123, "grad_accum": 4}, d, 2) == 123
    assert resolve_steps({"steps": 123, "tokens": None, "grad_accum": 4}, d, 2) == 123
    # 9B tokens / (2 GPUs x 4 x 160k) = 7031.25 -> 7032 steps
    assert resolve_steps({"steps": 123, "tokens": 9_000_000_000, "grad_accum": 4}, d, 2) == 7032
    # halving the micro-batch and doubling accumulation keeps the step count
    assert resolve_steps({"tokens": 9_000_000_000, "grad_accum": 8}, {"micro_batch_tokens": 80000}, 2) == 7032
    assert resolve_steps({"tokens": "4.5e9", "grad_accum": 4}, d, 1) == math.ceil(4.5e9 / 640000)


def test_share_fractions():
    # long store 800 tokens, short store 1000 tokens, short should be 20% -> 200 of 1000
    f = share_fractions([800, 1000], [None, 0.2])
    assert f[0] == 1.0 and abs(f[1] - 0.2) < 1e-9
    assert abs(800 / (800 + 1000 * f[1]) - 0.8) < 1e-9
    # not enough tokens for the target: keep everything
    assert share_fractions([800, 100], [None, 0.2]) == [1.0, 1.0]
    assert share_fractions([5, 6], [None, None]) == [1.0, 1.0]
    with pytest.raises(ValueError):
        share_fractions([5, 6], [None, 1.0])
    with pytest.raises(ValueError):
        share_fractions([5], [0.2])


def test_optimizer_avoids_optimi_triton_kernel():
    """optimi's Triton StableAdamW kernel needs a newer Triton than torch 2.6 ships (3.2): it must be off by default."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("optimi")
    from araedge.optim import make_optimizer

    model = torch.nn.Linear(4, 4)
    opt = make_optimizer(model, {"lr": 1e-3})
    assert type(opt).__name__ == "StableAdamW"
    assert all(not g.get("triton", False) for g in opt.param_groups)
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
