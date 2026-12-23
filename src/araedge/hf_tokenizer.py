"""Hugging Face fast tokenizer for an AraEdge SentencePiece model, with byte fallback kept.

transformers' DebertaV2Converter drops SentencePiece byte fallback. The default fast tokenizer therefore maps
characters outside the 64k vocabulary (emoji, rare symbols) to [UNK], while pre-training saw them as <0xNN>
byte tokens. `make_fast_tokenizer` builds the fast tokenizer with byte fallback, and `mismatches` checks it
token-for-token against SentencePiece (the tokenizer used to build the pre-training data).
"""
from __future__ import annotations

from pathlib import Path

# Probe strings for the equivalence check: Arabic with diacritics/tatweel, digits, Latin, emoji, rare scripts,
# odd whitespace. Byte fallback matters for the emoji and the rare characters.
PROBES = [
    "اللغة العربية من أوسع اللغات.",
    "قال الإمامُ الشافعيّ: العِلمُ ما نَفَع، ليس العلمُ ما حُفِظ.",
    "ـــجميلـــ جداً!!! 😂😂 🇸🇦 ❤️ #السعودية @user https://t.co/abc123",
    "سعر البرميل 85.75 دولار في 2026/12/23، أي ١٢٣٤٥ ريال.",
    "Transformers 2026: DeBERTa-v2 & ModernBERT (8192 tokens)",
    "  مسافات   زائدة\tو\nأسطر\r\nجديدة  ",
    "汉字 и кириллица ∑ ∞ ≠ ☃ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 ﷺ ﷽",
    "",
]


def make_fast_tokenizer(spm_model: str | Path, model_max_length: int = 8192):
    """DebertaV2TokenizerFast for `spm_model` that keeps SentencePiece byte fallback."""
    from tokenizers import Regex, decoders, normalizers
    from transformers import DebertaV2Tokenizer, DebertaV2TokenizerFast
    from transformers.convert_slow_tokenizer import DebertaV2Converter

    class ByteFallbackConverter(DebertaV2Converter):
        handle_byte_fallback = True

        def normalizer(self, proto):
            # SentencePiece order: character map first, then trim and collapse whitespace
            # (DebertaV2Converter trims first, which leaves a trailing "\n" as a stray "▁")
            steps = []
            if proto.normalizer_spec.precompiled_charsmap:
                steps.append(normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap))
            steps += [normalizers.Strip(), normalizers.Replace(Regex(" {2,}"), " ")]
            return normalizers.Sequence(steps)

        def decoder(self, replacement, add_prefix_space):
            return decoders.Sequence([decoders.Replace(replacement, " "), decoders.ByteFallback(), decoders.Fuse(),
                                      decoders.Strip(content=" ", left=1, right=0)])

    spm_model = str(spm_model)
    slow = DebertaV2Tokenizer(vocab_file=spm_model, do_lower_case=False, split_by_punct=False)
    backend = ByteFallbackConverter(slow).converted()
    return DebertaV2TokenizerFast(vocab_file=spm_model, tokenizer_object=backend, do_lower_case=False,
                                  split_by_punct=False, model_max_length=model_max_length)


def mismatches(tokenizer, spm_model: str | Path, texts) -> list[tuple[str, list[int], list[int]]]:
    """(text, hf_ids, spm_ids) for every text where the HF tokenizer differs from SentencePiece."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(spm_model))
    bad = []
    for t in texts:
        a = tokenizer(t, add_special_tokens=False)["input_ids"]
        b = sp.encode(t)
        if a != b:
            bad.append((t, a, b))
    return bad


def save_fast_tokenizer(spm_model: str | Path, out: str | Path, extra_texts=(), model_max_length: int = 8192):
    """Write tokenizer.json (+ spm.model and configs) to `out` after checking it against SentencePiece.

    tokenizer_config.json names the generic PreTrainedTokenizerFast, so AutoTokenizer loads tokenizer.json as is.
    Naming DebertaV2Tokenizer would let transformers 5 rebuild the tokenizer from spm.model without byte fallback.
    """
    import json

    tok = make_fast_tokenizer(spm_model, model_max_length)
    bad = mismatches(tok, spm_model, list(PROBES) + list(extra_texts))
    if bad:
        t, a, b = bad[0]
        raise AssertionError(f"{len(bad)} text(s) tokenize differently from SentencePiece, e.g. {t!r}:\n hf  {a}\n spm {b}")
    tok.save_pretrained(str(out))
    cfg_path = Path(out) / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return tok
