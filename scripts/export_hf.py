"""Export a trained encoder (discriminator or generator) as a standard Hugging Face DeBERTa-v2 model.

    python scripts/export_hf.py --ckpt runs/disc_m_phase2/final --tokenizer tokenizer/araedge-64k --out export/AraEdge-M

Only the encoder is exported (the RTD and window heads are training-only). The result loads with
transformers.AutoModel and with flashdeberta.FlashDebertaV2Model.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, DebertaV2Config, DebertaV2Model

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

ck, out = Path(args.ckpt), Path(args.out)
meta = json.loads((ck / "araedge.json").read_text(encoding="utf-8"))
cfg = DebertaV2Config(**meta["arch"])
model = DebertaV2Model(cfg)
sd = torch.load(ck / "model.pt", map_location="cpu")
prefix = "encoder.model."
enc = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
missing, unexpected = model.load_state_dict(enc, strict=False)
missing = [m for m in missing if "position_ids" not in m]
assert not missing and not unexpected, (missing, unexpected)
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out, safe_serialization=True)

hf_tok = Path(args.tokenizer) / "hf"
if hf_tok.exists():
    for f in hf_tok.iterdir():
        shutil.copy(f, out / f.name)
else:
    shutil.copy(Path(args.tokenizer) / "spm.model", out / "spm.model")

# sanity check: reload and encode a sentence
tok = AutoTokenizer.from_pretrained(out)
m = AutoModel.from_pretrained(out).eval()
x = tok("اللغة العربية من أوسع اللغات.", return_tensors="pt")
with torch.no_grad():
    h = m(**x).last_hidden_state
print(f"exported to {out}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, output {tuple(h.shape)}")
