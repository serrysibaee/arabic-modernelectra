import torch

from araedge.corruption import gumbel_sample, log_temperature, mask_tokens, s0_for


def test_temperature_schedule_hits_target():
    s0 = s0_for(40000, t_end=0.9)
    assert abs(log_temperature(40000, s0=s0) - 0.9) < 1e-9
    assert log_temperature(0, s0=s0) == 1.5
    assert abs(log_temperature(1000, s0=460) - 1.39) < 0.02  # paper: English model, T(1k) = 1.39


def test_mask_rates_and_specials():
    torch.manual_seed(0)
    ids = torch.randint(5, 1000, (200_000,))
    special = torch.zeros_like(ids, dtype=torch.bool)
    special[::50] = True
    x, sel = mask_tokens(ids, special, 0.3, mask_id=4, n_special=5, vocab_size=1000)
    assert not sel[special].any()
    assert abs(sel.float().sum() / (~special).sum() - 0.3) < 0.01
    assert abs((x[sel] == 4).float().mean() - 0.8) < 0.01
    assert (x[~sel] == ids[~sel]).all()
    assert (x[sel] >= 4).all()  # random replacements never use [PAD]/[CLS]/[SEP]/[UNK]


def test_gumbel_sampling_matches_softmax():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.0]]).repeat(100_000, 1)
    for t in (0.5, 1.0, 1.5):
        s = gumbel_sample(logits, t)
        freq = torch.bincount(s, minlength=3).float() / s.numel()
        assert torch.allclose(freq, torch.softmax(logits[0] / t, -1), atol=0.01)
