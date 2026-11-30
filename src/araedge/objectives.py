"""Training objectives: MLM for the generator, RTD + boundary-window reconstruction for the discriminator.

Each objective is an nn.Module whose forward takes a packed batch and returns a dict with
"loss" and detached metric tensors, so it can be wrapped in DistributedDataParallel directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .corruption import mask_tokens, sample_from_generator
from .modeling import Discriminator, Generator, packed_positions
from .window import chunked_cross_entropy, sample_windows, window_states


class SpecialIds:
    def __init__(self, meta: dict):
        self.pad, self.cls, self.sep = meta["pad_id"], meta["cls_id"], meta["sep_id"]
        self.unk, self.mask = meta["unk_id"], meta["mask_id"]
        self.n_special = meta.get("n_special", 5)  # ids below this are never sampled as random tokens
        self.vocab_size = meta["vocab_size"]


def _special_positions(cu_seqlens, total):
    pos, slen = packed_positions(cu_seqlens, total)
    return pos, slen, (pos == 0) | (pos == slen - 1)  # [CLS] and [SEP]


class MLMObjective(nn.Module):
    """Generator pre-training: masked language modelling at rate p (80/10/10)."""

    def __init__(self, gen: Generator, ids: SpecialIds, mask_prob: float = 0.3, logit_chunk: int = 8192):
        super().__init__()
        self.gen, self.ids, self.p, self.chunk = gen, ids, mask_prob, logit_chunk

    def forward(self, batch: dict, step: int = 0) -> dict:
        ids, cu, ms = batch["input_ids"], batch["cu_seqlens"], batch["max_seqlen"]
        _, _, special = _special_positions(cu, ids.numel())
        x, sel = mask_tokens(ids, special, self.p, self.ids.mask, self.ids.n_special, self.ids.vocab_size)
        h = self.gen(x, cu, ms)
        z = self.gen.project(h[sel])
        loss = chunked_cross_entropy(z, self.gen.encoder.word_embeddings.weight, self.gen.bias, ids[sel], self.chunk)
        return {"loss": loss, "mlm_loss": loss.detach(), "n_targets": sel.sum().detach()}


class ElectraObjective(nn.Module):
    """Discriminator: replaced-token detection + lambda * boundary-window reconstruction.

    The frozen generator is held outside the module's parameters (not synced by DDP, not saved).
    With window_weight == 0 the window head still trains, but as a *probe* on detached states and a
    detached token table, so it measures how much neighbourhood content pure RTD keeps without
    changing the encoder (useful for the lambda ablation).
    """

    def __init__(self, disc: Discriminator, gen: Generator, ids: SpecialIds, obj_cfg: dict):
        super().__init__()
        self.disc = disc
        self._gen = [gen]
        self.ids = ids
        self.p = float(obj_cfg.get("mask_prob", 0.3))
        self.lam = float(obj_cfg.get("window_weight", 0.003))
        self.rtd_w = float(obj_cfg.get("rtd_weight", 1.0))
        self.wmin, self.wmax = int(obj_cfg.get("window_min", 3)), int(obj_cfg.get("window_max", 12))
        self.combine = obj_cfg.get("window_combine", "interpolate")
        self.chunk = int(obj_cfg.get("logit_chunk", 8192))

    @property
    def gen(self) -> Generator:
        return self._gen[0]

    @torch.no_grad()
    def corrupt(self, batch: dict, temperature: float):
        ids, cu = batch["input_ids"], batch["cu_seqlens"]
        pos, slen, special = _special_positions(cu, ids.numel())
        x_in, sel = mask_tokens(ids, special, self.p, self.ids.mask, self.ids.n_special, self.ids.vocab_size)
        hg = self.gen(x_in, batch["gen_cu_seqlens"], batch["gen_max_seqlen"])
        samp = sample_from_generator(self.gen, hg[sel], temperature, self.chunk)
        x_c = ids.clone()
        x_c[sel] = samp
        y = (x_c != ids).float()  # a sample equal to the original counts as original
        return x_c, y, pos, slen, special

    def forward(self, batch: dict, temperature: float) -> dict:
        ids, cu, ms = batch["input_ids"], batch["cu_seqlens"], batch["max_seqlen"]
        x_c, y, pos, slen, special = self.corrupt(batch, temperature)
        h = self.disc(x_c, cu, ms)

        rtd_logits = self.disc.rtd_head(h).squeeze(-1).float()
        loss_rtd = F.binary_cross_entropy_with_logits(rtd_logits, y)

        ok, left, right, alpha = sample_windows(pos, slen, ~special, self.wmin, self.wmax)
        t = ok.nonzero().squeeze(1)
        probe = self.lam == 0.0
        hw = h.detach() if probe else h
        emb = self.disc.encoder.word_embeddings.weight
        emb = emb.detach() if probe else emb
        b = window_states(hw, left[t], right[t], alpha[t], self.disc.win_norm, self.combine)
        z = self.gen.project(self.disc.win_ffn(b))  # frozen generator LM transform (gradients flow through)
        loss_win = chunked_cross_entropy(z, emb, self.disc.win_bias, ids[t], self.chunk)

        loss = self.rtd_w * loss_rtd + (loss_win if probe else self.lam * loss_win)
        with torch.no_grad():
            pred = rtd_logits > 0
            rep = y.bool()
            metrics = {
                "rtd_loss": loss_rtd.detach(),
                "win_loss": loss_win.detach(),
                "rtd_acc": (pred == rep).float().mean(),
                "rtd_recall": (pred & rep).sum() / rep.sum().clamp(min=1),
                "replaced_frac": y.mean(),
            }
        return {"loss": loss, **metrics}

    @torch.no_grad()
    def diagnostic(self, batch: dict) -> dict:
        """RTD quality on an independent corruption at fixed T=1 (comparable across the T schedule)."""
        x_c, y, *_ = self.corrupt(batch, 1.0)
        h = self.disc(x_c, batch["cu_seqlens"], batch["max_seqlen"])
        logits = self.disc.rtd_head(h).squeeze(-1).float()
        pred, rep = logits > 0, y.bool()
        return {
            "diag_rtd_acc": (pred == rep).float().mean().item(),
            "diag_rtd_recall": ((pred & rep).sum() / rep.sum().clamp(min=1)).item(),
            "diag_rtd_precision": ((pred & rep).sum() / pred.sum().clamp(min=1)).item(),
        }
