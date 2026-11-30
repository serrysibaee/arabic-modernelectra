"""Boundary-window reconstruction (ModernELECTRA Sec. 3.4) and chunked cross-entropy."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sample_windows(pos: torch.Tensor, seqlen: torch.Tensor, valid: torch.Tensor, wmin: int = 3, wmax: int = 12,
                   generator: torch.Generator | None = None):
    """Sample one window per target token, in closed form (no rejection).

    For token i at position a = pos inside a sequence with b = seqlen-1-pos tokens to its right,
    a window [l, r] of width w strictly contains i iff 1 <= k = i-l <= w-2, l >= start, r <= end.
    Feasible widths are exactly 3..min(wmax, a+b+1) (given a, b >= 1); w is drawn uniformly from
    them, then k uniformly from [max(1, w-1-b), min(w-2, a)].

    Returns (ok, left, right, alpha) where left/right are *packed* indices and alpha = k/(w-1).
    Entries where ok is False are meaningless.
    """
    dev = pos.device
    a = pos
    b = seqlen - 1 - pos
    wcap = torch.clamp(a + b + 1, max=wmax)
    ok = valid & (a >= 1) & (b >= 1) & (wcap >= wmin)
    u1 = torch.rand(pos.shape, device=dev, generator=generator)
    u2 = torch.rand(pos.shape, device=dev, generator=generator)
    span_w = torch.clamp(wcap - wmin + 1, min=1)
    w = wmin + torch.minimum((u1 * span_w).long(), span_w - 1)
    kmin = torch.clamp(w - 1 - b, min=1)
    kmax = torch.minimum(w - 2, a)
    span_k = torch.clamp(kmax - kmin + 1, min=1)
    k = kmin + torch.minimum((u2 * span_k).long(), span_k - 1)
    idx = torch.arange(pos.numel(), device=dev)
    left = idx - k
    right = left + w - 1
    alpha = k.float() / (w - 1).float()
    return ok, left, right, alpha


def _ce_sum(z, weight, bias, y):
    logits = F.linear(z, weight, bias).float()
    return F.cross_entropy(logits, y, reduction="sum")


def chunked_cross_entropy(z: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, targets: torch.Tensor,
                          chunk: int = 8192) -> torch.Tensor:
    """Mean CE of softmax(z @ weight.T + bias); logits are built per chunk and recomputed in backward,
    so memory does not grow with the number of targets."""
    n = targets.numel()
    if n == 0:
        return z.sum() * 0.0
    total = z.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        if torch.is_grad_enabled():
            total = total + checkpoint(_ce_sum, z[sl], weight, bias, targets[sl], use_reentrant=False)
        else:
            total = total + _ce_sum(z[sl], weight, bias, targets[sl])
    return total / n


@torch.no_grad()
def chunked_accuracy(z, weight, bias, targets, chunk: int = 8192) -> float:
    correct = 0
    for i in range(0, targets.numel(), chunk):
        logits = F.linear(z[i:i + chunk], weight, bias)
        correct += (logits.argmax(-1) == targets[i:i + chunk]).sum().item()
    return correct / max(1, targets.numel())


def window_states(h: torch.Tensor, left, right, alpha, norm, combine: str = "interpolate") -> torch.Tensor:
    """Boundary representation b_i for each target (Eq. 5, or the concat ablation)."""
    hl, hr = h[left], h[right]
    a = alpha.to(h.dtype).unsqueeze(-1)
    if combine == "interpolate":
        return norm((1 - a) * hl + a * hr)
    return norm(torch.cat([hl, hr, a], dim=-1))
