"""StableAdamW + warmup-stable-decay schedule with 1-sqrt decay (ModernELECTRA Sec. 5.1)."""
from __future__ import annotations

import math

import torch


def param_groups(model: torch.nn.Module, lr: float, weight_decay: float, lr_mult_rel_heads: float = 1.0):
    """No decay for biases / norms / embeddings; optional LR multiplier for the relative-position
    embeddings and the training heads (used in the long-context phase)."""
    groups: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim < 2 or "norm" in name.lower() or "embeddings" in name
        # relative-position embeddings (+ their LayerNorm, "model.encoder.LayerNorm") and training heads
        boosted = any(k in name for k in ("rel_embeddings", "model.encoder.LayerNorm", "rtd_head", "win_"))
        key = (no_decay, boosted)
        groups.setdefault(key, []).append(p)
    out = []
    for (no_decay, boosted), params in groups.items():
        mult = lr_mult_rel_heads if boosted else 1.0
        out.append({"params": params, "weight_decay": 0.0 if no_decay else weight_decay,
                    "lr": lr * mult, "lr_mult": mult})
    return out


def make_optimizer(model, cfg: dict):
    groups = param_groups(model, cfg["lr"], cfg.get("weight_decay", 0.01), cfg.get("lr_mult_rel_heads", 1.0))
    betas, eps = tuple(cfg.get("betas", (0.9, 0.98))), float(cfg.get("eps", 1e-6))
    try:
        from optimi import StableAdamW

        kw = dict(lr=cfg["lr"], betas=betas, eps=eps, weight_decay=cfg.get("weight_decay", 0.01), decouple_lr=False)
        # optimi >= 0.3 picks its Triton kernel whenever Triton is installed; that kernel needs a newer Triton
        # than the one bundled with torch 2.6 (tl.sum(..., dtype=...)). The foreach (PyTorch) path is exact and,
        # for a ~40M-parameter model, just as fast in practice. Set train.optimizer_triton: true to opt in.
        try:
            return StableAdamW(groups, triton=bool(cfg.get("optimizer_triton", False)), **kw)
        except TypeError:  # optimi < 0.3 has no `triton` argument (and no Triton kernel)
            return StableAdamW(groups, **kw)
    except ImportError:  # pragma: no cover
        print("[optim] torch-optimi not installed; falling back to torch AdamW")
        return torch.optim.AdamW(groups, lr=cfg["lr"], betas=betas, eps=eps)


def wsd_factor(step: int, total: int, warmup: float, stable: float, decay: float, final_ratio: float) -> float:
    """LR multiplier: linear warmup, constant, then r + (1-r)(1 - sqrt(progress)) decay (Eq. 9).
    warmup/stable/decay are fractions of `total` steps."""
    tw = max(1, round(warmup * total))
    ts = round(stable * total)
    td = max(1, total - tw - ts) if decay > 0 else 0
    if step < tw:
        return (step + 1) / tw
    if step < tw + ts or td == 0:
        return 1.0
    prog = min(1.0, (step - tw - ts) / td)
    return final_ratio + (1.0 - final_ratio) * (1.0 - math.sqrt(prog))


def make_scheduler(opt, cfg: dict, total: int):
    f = lambda s: wsd_factor(s, total, cfg.get("warmup", 0.05), cfg.get("stable", 0.85), cfg.get("decay", 0.10),
                             cfg.get("final_lr_ratio", 0.1))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)
