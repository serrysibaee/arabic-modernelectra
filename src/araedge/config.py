"""YAML configs with `base:` inheritance and `--set a.b=c` overrides."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _merge(base, cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        set_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    node = cfg
    *parents, last = dotted.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def get_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def select(items: list, spec: Any = None) -> list:
    """Pick items by a Python-style slice ("0:48", "0:179:4", ":") or a comma list of indices ("1,61,121")."""
    if spec is None or str(spec).strip() in ("", ":"):
        return list(items)
    s = str(spec).strip()
    if ":" in s:
        parts = [int(p) if p.strip() else None for p in s.split(":")]
        if len(parts) > 3:
            raise ValueError(f"bad slice {spec!r}")
        return list(items)[slice(*parts)]
    return [items[int(i)] for i in s.split(",") if i.strip()]


def resolve_steps(tcfg: dict, dcfg: dict, world: int) -> int:
    """Optimiser steps: `train.tokens` (a token budget) wins over `train.steps` when it is set.

    tokens per step = GPUs x grad_accum x micro_batch_tokens (the packer fills each micro-batch to the budget).
    """
    tokens = tcfg.get("tokens")
    if tokens:
        per_step = int(world) * int(tcfg["grad_accum"]) * int(dcfg["micro_batch_tokens"])
        return max(1, math.ceil(float(tokens) / per_step))
    return int(tcfg["steps"])
