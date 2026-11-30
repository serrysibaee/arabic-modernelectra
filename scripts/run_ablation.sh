#!/usr/bin/env bash
# Controlled ablation on AraEdge-S (8L, ~5B tokens each, same data / generator / steps / seed).
# This is the ablation the ModernELECTRA paper lists as missing (Sec. 8).
#   bash scripts/run_ablation.sh            # all runs
#   bash scripts/run_ablation.sh lambda     # only the lambda sweep
set -euo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-2}
RUN="torchrun --standalone --nproc_per_node ${NGPU} -m araedge.train"
WHICH=${1:-all}

[ -f runs/gen_s/final/model.pt ] || $RUN --config configs/gen_s.yaml

if [[ $WHICH == all || $WHICH == lambda ]]; then
  for LAM in 0 0.001 0.003 0.01 0.03; do      # 0 = pure RTD (window head trained only as a detached probe)
    $RUN --config configs/disc_s.yaml --set objective.window_weight=$LAM --set out_dir=runs/abl_lambda_$LAM
  done
fi
if [[ $WHICH == all || $WHICH == width ]]; then
  $RUN --config configs/disc_s.yaml --set objective.window_max=6 --set out_dir=runs/abl_width_3_6
  $RUN --config configs/disc_s.yaml --set objective.window_min=8 --set objective.window_max=8 --set out_dir=runs/abl_width_fixed8
fi
if [[ $WHICH == all || $WHICH == combine ]]; then
  $RUN --config configs/disc_s.yaml --set objective.window_combine=concat --set out_dir=runs/abl_concat
fi
