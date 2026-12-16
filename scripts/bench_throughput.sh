#!/usr/bin/env bash
# Week-1 throughput test on synthetic data (no dataset needed). Prints tok_per_s for:
#   generator 8L, discriminator 16L at 512 tokens, and discriminator 16L on long rows (<= 8192).
#   bash scripts/bench_throughput.sh                       # GPUs from scripts/server.env (GPU 2)
#   CUDA_VISIBLE_DEVICES=2,3 bash scripts/bench_throughput.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
source scripts/gpus.sh
pick_gpus "${NGPU:-all}" || exit 1   # default: GPU 2 (scripts/server.env)
RUN="torchrun --standalone --nproc_per_node ${NGPU} -m araedge.train"
SYN='{vocab_size: 64000, min_len: 200, max_len: 510}'
LONG='{vocab_size: 64000, min_len: 4000, max_len: 8190}'   # Phase-2 rows are mostly ~8k
COMMON="--set train.log_every=10 --set train.save_every=100000 --set objective.diag_every=0"
rm -rf runs/bench_gen runs/bench_disc runs/bench_long   # leftovers of an earlier run would be resumed, not measured

echo "== generator 8L (512)"
$RUN --config configs/gen_m.yaml $COMMON --set out_dir=runs/bench_gen --set "data.synthetic=${SYN}" --set train.steps=40 \
  2>&1 | grep -E '^\{|setup|Error'

echo "== discriminator 16L (512)"
$RUN --config configs/disc_m_phase1.yaml $COMMON --set out_dir=runs/bench_disc --set "data.synthetic=${SYN}" \
  --set generator.checkpoint=runs/bench_gen/final --set train.steps=60 2>&1 | grep -E '^\{|setup|Error'

echo "== discriminator 16L (long rows, chunked generator attention)"
$RUN --config configs/disc_m_phase2.yaml $COMMON $(batch_args "$PHASE2_MICRO_TOKENS") --set out_dir=runs/bench_long --set "data.synthetic=${LONG}" \
  --set generator.checkpoint=runs/bench_gen/final --set init_from=null --set train.steps=40 2>&1 | grep -E '^\{|setup|Error'

echo "Ignore the first log line (compilation / warm-up). Real tokens per day = tok_per_s x 86400."
rm -rf runs/bench_gen runs/bench_disc runs/bench_long
