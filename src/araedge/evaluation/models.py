"""Model lists for the evaluation scripts (configs/eval/models.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml

ABLATION_DIR = Path("export/ablation")


def safe_name(path: str) -> str:
    return str(path).rstrip("/\\").replace("\\", "/").split("/")[-1] if Path(path).exists() else str(path).replace("/", "__")


def resolve(spec: str, registry="configs/eval/models.yaml") -> list[dict]:
    """'main' / 'ablation' / 'AraEdge-M-HQ,AraBERTv02' / 'export/foo' / 'org/model' -> [{name, path, group}]."""
    cfg = yaml.safe_load(Path(registry).read_text(encoding="utf-8"))
    models, sets = cfg.get("models", {}), cfg.get("sets", {})
    out, seen = [], set()

    def add(name, path, group):
        if name not in seen:
            seen.add(name)
            out.append({"name": name, "path": str(path), "group": group})

    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if part == "ablation":
            runs = sorted(d for d in ABLATION_DIR.glob("*") if (d / "config.json").exists())
            if not runs:
                raise FileNotFoundError(f"no exported ablation runs in {ABLATION_DIR} (run: bash scripts/run_eval.sh export)")
            for d in runs:
                add(d.name, d, "ablation")
        elif part in sets:
            for n in sets[part]:
                add(n, models[n]["path"], models[n].get("group", ""))
        elif part in models:
            add(part, models[part]["path"], models[part].get("group", ""))
        else:  # a path or a Hub id
            add(safe_name(part), part, "other")
    return out
