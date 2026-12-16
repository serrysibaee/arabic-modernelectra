"""Train the Arabic SentencePiece Unigram tokenizer (DeBERTa-v3 layout of special tokens).

    python scripts/train_tokenizer.py --parquet "data/raw/aramix/data/consensus/*.parquet" \
        --docs 2000000 --english-docs 100000 --vocab-size 64000 --out tokenizer/araedge-64k

Special ids: [PAD]=0 [CLS]=1 [SEP]=2 [UNK]=3 [MASK]=4. Byte fallback avoids [UNK] for rare characters.
Diacritics are kept (no normalisation beyond NFKC). vocab_size must stay <= 65535 (uint16 storage).
Outputs: spm.model, spm.vocab, meta.json and (if transformers is installed) a Hugging Face tokenizer in hf/.
"""
import argparse
import glob
import json
import math
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True, help="glob of parquet files with a `text` column (** allowed)")
ap.add_argument("--docs", type=int, default=2_000_000, help="Arabic documents to sample")
ap.add_argument("--english-docs", type=int, default=100_000, help="FineWeb-Edu docs for Latin script / code-switching (0 = none)")
ap.add_argument("--vocab-size", type=int, default=64000)
ap.add_argument("--max-line-chars", type=int, default=2000)
ap.add_argument("--sentences", type=int, default=12_000_000, help="lines sampled by SentencePiece")
ap.add_argument("--out", default="tokenizer/araedge-64k")
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
assert args.vocab_size <= 65535, "tokens are stored as uint16"

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
text_path = out / "train_text.txt"
rng = random.Random(args.seed)


def write_doc(f, text: str) -> int:
    n = 0
    for line in text.split("\n"):
        line = line.strip()
        if len(line) >= 10:
            f.write(line[: args.max_line_chars] + "\n")
            n += 1
    return n


if not text_path.exists():
    files = sorted(glob.glob(args.parquet, recursive=True))
    assert files, f"no files match {args.parquet}"
    quota = math.ceil(args.docs / len(files))
    n_docs = n_lines = 0
    with open(text_path, "w", encoding="utf-8") as f:
        for fp in files:
            pf = pq.ParquetFile(fp)
            p = min(1.0, quota / max(1, pf.metadata.num_rows))
            taken = 0
            for batch in pf.iter_batches(columns=["text"], batch_size=10_000):
                for t in batch.column(0).to_pylist():
                    if t and rng.random() < p:
                        n_lines += write_doc(f, t)
                        taken += 1
                if taken >= quota:
                    break
            n_docs += taken
            print(f"{Path(fp).name}: {taken} docs (total {n_docs})", flush=True)
        if args.english_docs:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            for i, ex in enumerate(ds):
                if i >= args.english_docs:
                    break
                n_lines += write_doc(f, ex["text"])
            print(f"english: {min(i, args.english_docs)} docs")
    print(f"wrote {n_lines} lines to {text_path}")

spm.SentencePieceTrainer.train(
    input=str(text_path),
    model_prefix=str(out / "spm"),
    vocab_size=args.vocab_size,
    model_type="unigram",
    character_coverage=0.9999,
    byte_fallback=True,
    split_digits=True,
    allow_whitespace_only_pieces=True,
    normalization_rule_name="nmt_nfkc",
    pad_id=0, pad_piece="[PAD]",
    bos_id=1, bos_piece="[CLS]",
    eos_id=2, eos_piece="[SEP]",
    unk_id=3, unk_piece="[UNK]",
    user_defined_symbols=["[MASK]"],
    input_sentence_size=args.sentences,
    shuffle_input_sentence=True,
    max_sentence_length=8192,
    train_extremely_large_corpus=True,
    num_threads=args.threads,
)

sp = spm.SentencePieceProcessor(model_file=str(out / "spm.model"))
meta = {"vocab_size": sp.get_piece_size(), "pad_id": 0, "cls_id": 1, "sep_id": 2, "unk_id": 3,
        "mask_id": sp.piece_to_id("[MASK]"), "n_special": 5, "spm_model": "spm.model"}
assert meta["mask_id"] == 4, meta
(out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
sample = "قال الإمامُ الشافعيّ: العِلمُ ما نَفَع، ليس العلمُ ما حُفِظ. Transformers 2026"
print(meta)
print(sp.encode(sample, out_type=str))

try:
    from transformers import DebertaV2Tokenizer

    tok = DebertaV2Tokenizer(vocab_file=str(out / "spm.model"), do_lower_case=False, split_by_punct=False)
    tok.save_pretrained(str(out / "hf"))
    print("saved Hugging Face tokenizer to", out / "hf")
except Exception as e:  # transformers optional here
    print("skipped HF tokenizer export:", e)
