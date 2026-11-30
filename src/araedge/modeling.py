"""Encoder, generator and discriminator modules.

Both networks are DeBERTa-v2 encoders in the EdgeCoder layout (disentangled relative attention,
no absolute positions, factorized 128-d token embedding). Inputs are always *packed*: the real
tokens of all sequences end to end, ``input_ids`` (T,), with ``cu_seqlens`` (B+1,) boundaries.

backend="flash": FlashDeBERTa kernels on GPU (the training path).
backend="hf":    transformers' eager DebertaV2Model; the packed batch is padded and re-packed
                 around it. Same parameters and outputs, used for CPU tests and debugging.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_DEFAULTS = dict(
    hidden_size=384,
    intermediate_size=1536,
    num_attention_heads=6,
    embedding_size=128,
    hidden_act="gelu",
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
    max_position_embeddings=2048,  # = max relative distance (max_relative_positions=-1)
    type_vocab_size=0,
    initializer_range=0.02,
    layer_norm_eps=1e-7,
    relative_attention=True,
    max_relative_positions=-1,
    position_buckets=512,
    pos_att_type=["p2c", "c2p"],
    share_att_key=True,
    norm_rel_ebd="layer_norm",
    position_biased_input=False,
    pad_token_id=0,
    legacy=True,
)


def make_config(vocab_size: int, num_hidden_layers: int, backend: str = "flash", **overrides):
    kw = {**ARCH_DEFAULTS, **overrides, "vocab_size": vocab_size, "num_hidden_layers": num_hidden_layers}
    if backend == "flash":
        from flashdeberta.model import DebertaV2Config
    else:
        from transformers import DebertaV2Config
    return DebertaV2Config(**kw)


def config_to_dict(config) -> dict:
    keys = list(ARCH_DEFAULTS) + ["vocab_size", "num_hidden_layers"]
    return {k: getattr(config, k) for k in keys}


# ----------------------------------------------------------------------------- packing helpers
def packed_positions(cu_seqlens: torch.Tensor, total: int):
    """(position inside its sequence, length of its sequence) for every packed token."""
    idx = torch.arange(total, device=cu_seqlens.device)
    seq = torch.searchsorted(cu_seqlens[1:].to(torch.long), idx, right=True)
    starts = cu_seqlens[:-1].to(torch.long)
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
    return idx - starts[seq], lens[seq]


def unpack_to_padded(x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, pad_value=0):
    pos, _ = packed_positions(cu_seqlens, x.shape[0])
    b = cu_seqlens.numel() - 1
    seq = torch.searchsorted(cu_seqlens[1:].to(torch.long), torch.arange(x.shape[0], device=x.device), right=True)
    out = x.new_full((b, max_seqlen, *x.shape[1:]), pad_value)
    out[seq, pos] = x
    mask = torch.zeros(b, max_seqlen, dtype=torch.long, device=x.device)
    mask[seq, pos] = 1
    return out, mask, (seq, pos)


class Encoder(nn.Module):
    def __init__(self, config, backend: str = "flash"):
        super().__init__()
        self.backend = backend
        if backend == "flash":
            from flashdeberta import FlashDebertaV2Model

            self.model = FlashDebertaV2Model(config)
        elif backend == "hf":
            from transformers import DebertaV2Model

            config._attn_implementation = "eager"
            self.model = DebertaV2Model(config)
        else:
            raise ValueError(f"unknown backend {backend!r}")

    @property
    def word_embeddings(self) -> nn.Embedding:
        return self.model.embeddings.word_embeddings

    def forward(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        if self.backend == "flash":
            return self.model(input_ids=input_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen).last_hidden_state
        padded, mask, (seq, pos) = unpack_to_padded(input_ids, cu_seqlens, max_seqlen)
        h = self.model(input_ids=padded, attention_mask=mask).last_hidden_state
        return h[seq, pos]


# ----------------------------------------------------------------------------- generator
class LMTransform(nn.Module):
    """Dense(hidden -> embedding_size) -> GELU -> LayerNorm, as in DeBERTa's legacy MLM head."""

    def __init__(self, hidden: int, emb: int, eps: float):
        super().__init__()
        self.dense = nn.Linear(hidden, emb)
        self.norm = nn.LayerNorm(emb, eps=eps)

    def forward(self, x):
        return self.norm(F.gelu(self.dense(x)))


class Generator(nn.Module):
    """MLM generator: encoder + LM transform, decoded against its own (tied) token table."""

    def __init__(self, config, backend: str = "flash"):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config, backend)
        self.transform = LMTransform(config.hidden_size, config.embedding_size, config.layer_norm_eps)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, input_ids, cu_seqlens, max_seqlen):
        return self.encoder(input_ids, cu_seqlens, max_seqlen)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Hidden states -> 128-d factorized space (the 'LM transform' tau_G)."""
        return self.transform(h)


# ----------------------------------------------------------------------------- discriminator
class Discriminator(nn.Module):
    """Released encoder + training-only RTD head and boundary-window head."""

    def __init__(self, config, backend: str = "flash", window_combine: str = "interpolate"):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.encoder = Encoder(config, backend)
        self.rtd_head = nn.Sequential(nn.LayerNorm(d, eps=config.layer_norm_eps), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.window_combine = window_combine
        win_in = d if window_combine == "interpolate" else 2 * d + 1
        self.win_norm = nn.LayerNorm(win_in, eps=config.layer_norm_eps)
        self.win_ffn = nn.Sequential(nn.Linear(win_in, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.win_bias = nn.Parameter(torch.zeros(config.vocab_size))
        for m in [self.rtd_head, self.win_ffn]:
            for p in m.modules():
                if isinstance(p, nn.Linear):
                    nn.init.normal_(p.weight, std=config.initializer_range)
                    nn.init.zeros_(p.bias)

    def forward(self, input_ids, cu_seqlens, max_seqlen):
        return self.encoder(input_ids, cu_seqlens, max_seqlen)

    @torch.no_grad()
    def init_embeddings_from(self, gen: Generator) -> None:
        """Copy the generator's token table and embedding projection (not tied afterwards)."""
        src, dst = gen.encoder.model.embeddings, self.encoder.model.embeddings
        dst.word_embeddings.weight.copy_(src.word_embeddings.weight)
        if dst.embed_proj is not None and src.embed_proj is not None:
            dst.embed_proj.weight.copy_(src.embed_proj.weight)
        self.win_bias.copy_(gen.bias)


# ----------------------------------------------------------------------------- save / load
def save_model(module: nn.Module, out_dir: str | Path, extra: dict | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, out / "model.pt")
    meta = {"arch": config_to_dict(module.config), **(extra or {})}
    (out / "araedge.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load_generator(ckpt_dir: str | Path, backend: str, map_location="cpu") -> Generator:
    meta = json.loads((Path(ckpt_dir) / "araedge.json").read_text(encoding="utf-8"))
    arch = dict(meta["arch"])
    cfg = make_config(arch.pop("vocab_size"), arch.pop("num_hidden_layers"), backend, **arch)
    gen = Generator(cfg, backend)
    gen.load_state_dict(torch.load(Path(ckpt_dir) / "model.pt", map_location=map_location))
    return gen
