import pytest
import torch

from araedge.modeling import Encoder, make_config


def _batch(lengths, vocab=200):
    ids = torch.randint(5, vocab, (sum(lengths),))
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    return ids, torch.tensor(cu, dtype=torch.int32), max(lengths)


def test_hf_packed_equals_unpacked():
    """The hf backend must give each sequence the same states whether packed or alone."""
    torch.manual_seed(0)
    cfg = make_config(200, 2, "hf", hidden_size=64, intermediate_size=128, num_attention_heads=2, embedding_size=32,
                      hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    enc = Encoder(cfg, "hf").eval()
    ids, cu, ms = _batch([7, 30, 12])
    with torch.no_grad():
        h = enc(ids, cu, ms)
        for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
            alone = enc(ids[s:e], torch.tensor([0, e - s], dtype=torch.int32), e - s)
            assert torch.allclose(h[s:e], alone, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_flash_matches_hf():
    """FlashDeBERTa packed path vs transformers eager with the same weights (run on the server)."""
    pytest.importorskip("flashdeberta")
    torch.manual_seed(0)
    kw = dict(hidden_size=384, intermediate_size=1536, num_attention_heads=6, embedding_size=128,
              hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    hf = Encoder(make_config(1000, 4, "hf", **kw), "hf").cuda().eval()
    fl = Encoder(make_config(1000, 4, "flash", **kw), "flash").cuda().eval()
    _, unexpected = fl.load_state_dict(hf.state_dict(), strict=False)
    assert not unexpected, unexpected
    ids, cu, ms = _batch([100, 513, 2048, 7], vocab=1000)
    ids, cu = ids.cuda(), cu.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a, b = hf(ids, cu, ms).float(), fl(ids, cu, ms).float()
    rel = ((a - b).norm() / a.norm()).item()
    assert rel < 2e-2, rel
