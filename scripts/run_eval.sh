#!/usr/bin/env bash
# Downstream evaluation of AraEdge, the ablation runs and the baselines (one GPU; run several copies on different
# GPUs with different model sets to go faster).
#
#   bash scripts/run_eval.sh export              # (re-)export AraEdge-M-HQ, its Phase-1 checkpoint and finished ablation runs
#   bash scripts/run_eval.sh finetune [models]   # fine-tuning suite (default models: main, tasks: default)
#   bash scripts/run_eval.sh embed [models]      # one contrastive pass on mMARCO-ar, then MTEB-Arabic
#   bash scripts/run_eval.sh raw [models]        # MTEB-Arabic on the mean-pooled pre-trained encoders (no training)
#   bash scripts/run_eval.sh ablation            # export + quick fine-tuning suite + raw and contrastive MTEB on export/ablation/*
#   bash scripts/run_eval.sh report              # -> results/report.md
#   bash scripts/run_eval.sh all                 # export, finetune, embed, raw, report for the main set
#
# [models]: a set from configs/eval/models.yaml (main, ours, small, ablation), model names, paths or Hub ids.
# Environment (all optional):
#   CUDA_VISIBLE_DEVICES=3   which GPU (default: DEFAULT_GPUS in scripts/server.env); a busy GPU is refused
#   TASKS=default            fine-tuning suite or task list (configs/eval/tasks.yaml); the ablation stage uses quick
#   LRS=2e-5,5e-5,1e-4,2e-4  learning rates swept at seed 0      SEEDS=3   seeds at the best LR
#   MTEB=default             default | long | all | MTEB task names
#   TRAIN_EXAMPLES=500000    mMARCO-ar triples for the contrastive pass
# Everything resumes: finished runs, contrastive models and MTEB tasks are skipped on re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then source .venv/bin/activate; fi

STAGE=${1:-}
MODELS=${2:-main}
TASKS=${TASKS:-default}
LRS=${LRS:-2e-5,5e-5,1e-4,2e-4}
SEEDS=${SEEDS:-3}
MTEB=${MTEB:-default}
TRAIN_EXAMPLES=${TRAIN_EXAMPLES:-500000}
source scripts/gpus.sh
case "$STAGE" in
  finetune|embed|raw|ablation|all) pick_gpus 1 || exit 1 ;;
esac
mkdir -p logs
if [[ -n "$STAGE" ]]; then exec > >(tee -a "logs/eval_${STAGE}.log") 2>&1; fi

export_one() {  # export_one <checkpoint dir> <tokenizer> <out>: skipped when the export is newer than the checkpoint
  local ck=$1 tok=$2 out=$3
  [[ -f $ck/model.pt ]] || { echo "   skip $out: $ck not finished"; return 0; }
  if [[ $out/araedge_export.json -nt $ck/model.pt ]]; then echo "   up to date: $out"; return 0; fi
  python scripts/export_hf.py --ckpt "$ck" --tokenizer "$tok" --out "$out"
}

do_export() {
  local TOK=tokenizer/araedge-hq-64k
  echo "== export (fast tokenizer with byte fallback)"
  export_one runs/hq/disc_phase2/final $TOK export/AraEdge-M-HQ
  export_one runs/hq/disc_phase1/final $TOK export/AraEdge-M-HQ-phase1
  for ck in runs/hq/abl_*/final; do
    [[ -d $ck ]] || continue
    export_one "$ck" $TOK "export/ablation/$(basename "$(dirname "$ck")")"
  done
}

finetune() { python scripts/eval_finetune.py --models "$1" --tasks "$2" --lrs "$LRS" --seeds "$SEEDS"; }
embed()    { python scripts/eval_embed.py --models "$1" --mode "$2" --mteb "$MTEB" --train-examples "$TRAIN_EXAMPLES"; }

case "$STAGE" in
  export)   do_export ;;
  finetune) finetune "$MODELS" "$TASKS" ;;
  embed)    embed "$MODELS" contrastive ;;
  raw)      embed "$MODELS" raw ;;
  ablation)
    do_export
    finetune ablation "${TASKS/#default/quick}" || echo "WARNING: some fine-tuning runs failed (see above); continuing"
    embed ablation raw || echo "WARNING: some raw embedding runs failed (see above); continuing"
    embed ablation contrastive || echo "WARNING: some embedding runs failed (see above); continuing"
    python scripts/eval_report.py --models ablation --out results/report_ablation.md
    ;;
  report)   python scripts/eval_report.py ${2:+--models "$2"} ;;
  all)
    do_export
    finetune "$MODELS" "$TASKS" || echo "WARNING: some fine-tuning runs failed (see above); continuing"
    embed "$MODELS" contrastive || echo "WARNING: some embedding runs failed (see above); continuing"
    embed "$MODELS" raw || echo "WARNING: some raw embedding runs failed (see above); continuing"
    python scripts/eval_report.py
    ;;
  *) echo "usage: [CUDA_VISIBLE_DEVICES=3] $0 {export|finetune|embed|raw|ablation|report|all} [models]"; exit 1 ;;
esac
