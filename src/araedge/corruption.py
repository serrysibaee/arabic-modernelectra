"""BERT-style masking, generator sampling and the hard-negative temperature curriculum."""
from __future__ import annotations

import math

import torch


def log_temperature(step: int, t0: float = 1.5, c: float = 0.1, s0: float = 100.0) -> float:
    """T(s) = T0 - c * ln(1 + s / s0)   (ModernELECTRA Eq. 2)."""
    return t0 - c * math.log1p(step / s0)


def s0_for(total_steps: int, t_end: float = 0.9, t0: float = 1.5, c: float = 0.1) -> float:
    """s0 such that T(total_steps) = t_end."""
    return total_steps / (math.exp((t0 - t_end) / c) - 1.0)


def temperature_fn(cfg: dict, total_steps: int):
    if cfg.get("schedule", "log") == "constant":
        value = float(cfg["value"])
        return lambda step: value
    t0, c = float(cfg.get("t0", 1.5)), float(cfg.get("c", 0.1))
    s0 = cfg.get("s0", "auto")
    s0 = s0_for(total_steps, float(cfg.get("t_end", 0.9)), t0, c) if s0 == "auto" else float(s0)
    return lambda step: log_temperature(step, t0, c, s0)


def mask_tokens(ids: torch.Tensor, special: torch.Tensor, p: float, mask_id: int, n_special: int,
                vocab_size: int, generator: torch.Generator | None = None):
    """Select positions with prob p (never specials); 80% -> [MASK], 10% random, 10% unchanged.

    Returns (masked input, selection mask).
    """
    dev = ids.device
    sel = (torch.rand(ids.shape, device=dev, generator=generator) < p) & ~special
    r = torch.rand(ids.shape, device=dev, generator=generator)
    x = ids.clone()
    x[sel & (r < 0.8)] = mask_id
    rnd = sel & (r >= 0.8) & (r < 0.9)
    x[rnd] = torch.randint(n_special, vocab_size, ids.shape, device=dev, generator=generator)[rnd]
    return x, sel


def gumbel_sample(logits: torch.Tensor, temperature: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample from softmax(logits / T) with the Gumbel-max trick (works in chunks, no softmax)."""
    u = torch.rand(logits.shape, device=logits.device, generator=generator, dtype=torch.float32)
    g = -torch.log(-torch.log(u.clamp_(1e-10, 1.0 - 1e-7)))
    return (logits.float() / temperature + g).argmax(dim=-1)


@torch.no_grad()
def sample_from_generator(gen, h_sel: torch.Tensor, temperature: float, chunk: int = 8192,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """Generator hidden states at selected positions -> sampled token ids (chunked vocab projection)."""
    out = []
    w = gen.encoder.word_embeddings.weight
    for i in range(0, h_sel.shape[0], chunk):
        logits = torch.nn.functional.linear(gen.project(h_sel[i:i + chunk]), w, gen.bias)
        out.append(gumbel_sample(logits, temperature, generator))
    return torch.cat(out) if out else h_sel.new_zeros(0, dtype=torch.long)
