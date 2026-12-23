"""Export a trained encoder (discriminator or generator) as a standard Hugging Face DeBERTa-v2 model.

    python scripts/export_hf.py --ckpt runs/disc_m_phase2/final --tokenizer tokenizer/araedge-64k --out export/AraEdge-M

Only the encoder is exported (the RTD and window heads are training-only). The result loads with
transformers.AutoModel and with flashdeberta.FlashDebertaV2Model. The tokenizer is a fast DeBERTa-v2 tokenizer that
keeps SentencePiece byte fallback (checked token-for-token against SentencePiece, see araedge/hf_tokenizer.py).
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, DebertaV2Config, DebertaV2Model

from araedge.hf_tokenizer import save_fast_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-length", type=int, default=8192, help="tokenizer model_max_length (positions are relative)")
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

import sentencepiece as spm

n_pieces = spm.SentencePieceProcessor(model_file=str(Path(args.tokenizer) / "spm.model")).get_piece_size()
assert n_pieces <= cfg.vocab_size, f"tokenizer has {n_pieces} pieces but the model only {cfg.vocab_size} embeddings"
# files of an earlier export (e.g. the slow tokenizer without byte fallback)
for stale in ("araedge_export.json", "added_tokens.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "spm.model"):
    (out / stale).unlink(missing_ok=True)
save_fast_tokenizer(Path(args.tokenizer) / "spm.model", out, model_max_length=args.max_length)

# sanity check: reload and encode a sentence (the emoji must become byte tokens, not [UNK])
tok = AutoTokenizer.from_pretrained(out)
m = AutoModel.from_pretrained(out).eval()
x = tok("اللغة العربية من أوسع اللغات 😂", return_tensors="pt")
assert tok.is_fast and tok.unk_token_id not in x["input_ids"][0].tolist(), "tokenizer produced [UNK]"
with torch.no_grad():
    h = m(**x).last_hidden_state
(out / "araedge_export.json").write_text(json.dumps(  # written last: marks a complete export
    {"ckpt": str(ck), "tokenizer": str(args.tokenizer), "source": meta.get("mode"), "step": meta.get("step")}, indent=1),
    encoding="utf-8")
print(f"exported to {out}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, output {tuple(h.shape)}, "
      f"fast tokenizer with byte fallback")
