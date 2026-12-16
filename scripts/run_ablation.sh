#!/usr/bin/env bash
# Controlled ablation on AraEdge-S (8L, ~5B tokens each, same data / generator / steps / seed).
# This is the ablation the ModernELECTRA paper lists as missing (Sec. 8).
#   bash scripts/run_ablation.sh                # all runs, AraMix `matched` data (run_pipeline.sh data)
#   bash scripts/run_ablation.sh lambda         # only the lambda sweep
#   DATA=hq bash scripts/run_ablation.sh        # same grid on the AraMix-HQ data (run_hq.sh data)
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
source scripts/gpus.sh
pick_gpus "${NGPU:-all}" || exit 1   # default: GPU 2 (scripts/server.env)
RUN="torchrun --standalone --nproc_per_node ${NGPU} -m araedge.train $(batch_args)"
WHICH=${1:-all}

if [[ ${DATA:-matched} == hq ]]; then
  R=runs/hq
  D="--set data.rows=data/rows/hq_phase1.npy --set tokenizer=tokenizer/araedge-hq-64k"
else
  R=runs
  D=""
fi
GEN="$D --set generator.checkpoint=$R/gen_s/final"

[ -f $R/gen_s/final/model.pt ] || $RUN --config configs/gen_s.yaml $D --set out_dir=$R/gen_s

if [[ $WHICH == all || $WHICH == lambda ]]; then
  for LAM in 0 0.001 0.003 0.01 0.03; do      # 0 = pure RTD (window head trained only as a detached probe)
    $RUN --config configs/disc_s.yaml $GEN --set objective.window_weight=$LAM --set out_dir=$R/abl_lambda_$LAM
  done
fi
if [[ $WHICH == all || $WHICH == width ]]; then
  $RUN --config configs/disc_s.yaml $GEN --set objective.window_max=6 --set out_dir=$R/abl_width_3_6
  $RUN --config configs/disc_s.yaml $GEN --set objective.window_min=8 --set objective.window_max=8 --set out_dir=$R/abl_width_fixed8
fi
if [[ $WHICH == all || $WHICH == combine ]]; then
  $RUN --config configs/disc_s.yaml $GEN --set objective.window_combine=concat --set out_dir=$R/abl_concat
fi
