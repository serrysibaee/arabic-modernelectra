#!/usr/bin/env bash
# Full AraEdge-M pipeline, one stage at a time:
#   bash scripts/run_pipeline.sh data        # download AraMix + train tokenizer + tokenize + build rows
#   bash scripts/run_pipeline.sh gen         # generator (8L, ~10B tokens)
#   bash scripts/run_pipeline.sh phase1      # discriminator Phase 1 (16L, 512 tokens, ~50B tokens)
#   bash scripts/run_pipeline.sh phase2      # long-context decay (<= 8192 tokens, ~4B tokens)
#   bash scripts/run_pipeline.sh export      # Hugging Face model in export/AraEdge-M
# Every training stage resumes automatically if re-run. Use tmux/screen or nohup on the server.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
source scripts/gpus.sh
if ! pick_gpus "${NGPU:-all}"; then [[ ${1:-} =~ ^(gen|phase1|phase2)$ ]] && exit 1; NGPU=${NGPU:-1}; fi
WORKERS=${WORKERS:-$(nproc)}
RUN="torchrun --standalone --nproc_per_node ${NGPU} -m araedge.train $(batch_args)"
TOK=tokenizer/araedge-64k

case "${1:-}" in
  data)
    python scripts/download_data.py aramix-matched --out data/raw/aramix
    python scripts/download_data.py aramix-minhash --shards 0:60 --out data/raw/aramix
    [ -f $TOK/meta.json ] || python scripts/train_tokenizer.py --parquet "data/raw/aramix/data/consensus/*.parquet" \
        --docs 2000000 --english-docs 100000 --vocab-size 64000 --out $TOK
    python scripts/tokenize_corpus.py --inputs "data/raw/aramix/data/consensus/*.parquet" --tokenizer $TOK \
        --out data/tok/matched --workers "$WORKERS"
    python scripts/tokenize_corpus.py --inputs "data/raw/aramix/data/minhash_deduped/*.parquet" --tokenizer $TOK \
        --out data/tok/long --min-chars 6000 --workers "$WORKERS"
    python scripts/build_rows.py --spec configs/data/phase1.yaml
    python scripts/build_rows.py --spec configs/data/phase2.yaml
    python scripts/build_rows.py --spec configs/data/ablation.yaml
    ;;
  gen)    $RUN --config configs/gen_m.yaml "${@:2}" ;;
  phase1) $RUN --config configs/disc_m_phase1.yaml "${@:2}" ;;
  phase2) $RUN --config configs/disc_m_phase2.yaml "${@:2}" ;;
  export) python scripts/export_hf.py --ckpt runs/disc_m_phase2/final --tokenizer $TOK --out export/AraEdge-M ;;
  *) echo "usage: $0 {data|gen|phase1|phase2|export} [--set key=value ...]"; exit 1 ;;
esac
