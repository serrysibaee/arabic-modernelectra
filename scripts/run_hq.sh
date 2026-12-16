#!/usr/bin/env bash
# Small-budget AraEdge-M run on AraMix-HQ (default 10B discriminator tokens; BUDGET=5 for 5B).
#
#   bash scripts/run_hq.sh plan          # print GPUs / batch / steps / shards only
#   bash scripts/run_hq.sh preflight     # GPUs, disk, RAM, HF token, the plan (no download)
#   bash scripts/run_hq.sh data          # download -> tokenizer -> tokenize -> row indices
#   bash scripts/run_hq.sh gen           # 8L generator       (20% of BUDGET)
#   bash scripts/run_hq.sh phase1        # 16L discriminator  (90% of BUDGET, 512 tokens)
#   bash scripts/run_hq.sh phase2        # long-context decay (10% of BUDGET, <= 8192 tokens)
#   bash scripts/run_hq.sh export        # -> export/AraEdge-M-HQ (Hugging Face format)
#   bash scripts/run_hq.sh all           # everything above, in order
#
# Environment (all optional):
#   BUDGET=10        discriminator tokens in billions (generator gets another 20%)
#   CUDA_VISIBLE_DEVICES=0,1   which GPUs to use (default: all). NGPU follows it unless set explicitly.
#   TOK_PER_STEP=1280000       tokens per optimiser step, kept the same for any GPU count (grad_accum is derived)
#   MICRO_TOKENS=160000        real tokens per GPU per micro-batch; lower it (e.g. 80000) if a GPU runs out of memory
#   WIKI=1           add Arabic Wikipedia to Phase 1 (~3-5% of tokens); WIKI=0 = AraMix-HQ only
#   HQ_SHARDS=...    override the AraMix-HQ shard slice (default: stepped slice sized from BUDGET)
#   WORKERS=...      tokenizer processes (default: min(CPUs, RAM_GB/6))
#   HF_TOKEN=...     Hugging Face token (avoids download rate limits)
# Extra arguments after a training stage are passed to the trainer, e.g.
#   bash scripts/run_hq.sh phase1 --set wandb.project=araedge
# Training stages resume automatically from their latest checkpoint. Run inside tmux.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then source .venv/bin/activate; fi

STAGE=${1:-}
BUDGET=${BUDGET:-10}
WIKI=${WIKI:-1}
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  NGPU=${NGPU:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)}
else
  NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
fi
[[ "$NGPU" -ge 1 ]] || NGPU=1
TOK_PER_STEP=${TOK_PER_STEP:-1280000}
MICRO_TOKENS=${MICRO_TOKENS:-160000}
ACCUM=$(awk -v t="$TOK_PER_STEP" -v g="$NGPU" -v m="$MICRO_TOKENS" 'BEGIN{a=int(t/(g*m)+0.5); print (a<1?1:a)}')
BATCH="--set train.grad_accum=${ACCUM} --set data.micro_batch_tokens=${MICRO_TOKENS}"
MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
WORKERS=${WORKERS:-$(( MEM_GB / 6 < $(nproc) ? MEM_GB / 6 : $(nproc) ))}
[[ "$WORKERS" -ge 1 ]] || WORKERS=1
TOK=tokenizer/araedge-hq-64k
RUN="torchrun --standalone --nproc_per_node ${NGPU} -m araedge.train"

# ---- token budgets (integers; %.0f avoids 32-bit overflow in some awks)
GEN_TOK=$(awk -v b="$BUDGET" 'BEGIN{printf "%.0f", b*0.2e9}')
P1_TOK=$(awk -v b="$BUDGET" 'BEGIN{printf "%.0f", b*0.9e9}')
P2_TOK=$(awk -v b="$BUDGET" 'BEGIN{printf "%.0f", b*0.1e9}')
# ---- AraMix-HQ shards: ~0.24B tokens per shard (estimate) -> enough shards for Phase 1 + 15% margin,
#      taken as a stepped slice because the shards are sorted by source. Shards 1, 61, 121 are held out
#      for the Phase-2 short rows and never used in Phase 1.
STEP=$(awk -v b="$BUDGET" 'BEGIN{need=int(b*0.9*1.15/0.24)+1; s=int(179/need); print (s<1?1:s)}')
HQ_SHARDS=${HQ_SHARDS:-0:179:${STEP}}
HELDOUT=1:179:60

mkdir -p logs
if [[ -n "$STAGE" ]]; then exec > >(tee -a "logs/hq_${STAGE}.log") 2>&1; fi

plan() {
  local per_step=$(( NGPU * ACCUM * MICRO_TOKENS ))
  echo "== plan: BUDGET=${BUDGET}B  NGPU=${NGPU} (GPUs: ${CUDA_VISIBLE_DEVICES:-all})  grad_accum=${ACCUM}  WIKI=${WIKI}  WORKERS=${WORKERS}  RAM=${MEM_GB}GB"
  echo "   AraMix-HQ shards ${HQ_SHARDS} (held out: ${HELDOUT}), FinePDFs-Edu Arabic (all 8 shards)$([[ $WIKI == 1 ]] && echo ', Arabic Wikipedia')"
  awk -v g="$GEN_TOK" -v p1="$P1_TOK" -v p2="$P2_TOK" -v s="$per_step" 'BEGIN{
    printf "   generator %.1fB tok ~%d steps | phase1 %.1fB tok ~%d steps | phase2 %.1fB tok ~%d steps  (%.2fM tok/step)\n",
      g/1e9, g/s+0.999, p1/1e9, p1/s+0.999, p2/1e9, p2/s+0.999, s/1e6 }'
}

check_selection() {  # refuse to mix two different shard selections in one data/ directory
  local stamp=data/.hq_selection want="${HQ_SHARDS} exclude ${HELDOUT}"
  mkdir -p data
  if [[ -f $stamp && "$(cat $stamp)" != "$want" ]]; then
    echo "ERROR: data/ was built with AraMix-HQ shards '$(cat $stamp)', now '${want}'."
    echo "       Use the same BUDGET/HQ_SHARDS, or remove data/raw/hq data/tok/hq data/rows/hq_* data/.hq_selection"
    exit 1
  fi
  echo "$want" > $stamp
}

epochs() {
  python - "$GEN_TOK" "$P1_TOK" "$P2_TOK" <<'EOF'
import json, sys
g, p1, p2 = (int(x) for x in sys.argv[1:4])
r1 = json.load(open("data/rows/hq_phase1.json"))["tokens"]
r2 = json.load(open("data/rows/hq_phase2.json"))["tokens"]
print(f"== phase1 rows {r1/1e9:.2f}B tokens: generator reads {g/r1:.2f} epochs, phase1 {p1/r1:.2f} epochs")
print(f"== phase2 rows {r2/1e9:.2f}B tokens: phase2 reads {p2/r2:.2f} epochs")
if p1 / r1 > 1.05:
    print("   NOTE: Phase 1 repeats data. For a single pass, download more shards (e.g. HQ_SHARDS=0:179:3 after removing data/raw/hq,"
          " data/tok/hq, data/rows/hq_*, data/.hq_selection) or lower BUDGET.")
EOF
}

case "$STAGE" in
  plan) plan ;;
  preflight)
    plan
    echo "== GPUs";  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || echo "   no nvidia-smi"
    python -c "import torch; print('   torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'bf16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"  || echo "   WARNING: torch not importable"
    python -c "import flashdeberta, triton; print('   flashdeberta OK, triton', triton.__version__)" || echo "   WARNING: flashdeberta/triton missing (bash scripts/setup_server.sh)"
    echo "== disk (need ~90 GB free at BUDGET=10, ~60 GB at BUDGET=5)"; df -h . | tail -1 || true
    echo "== RAM"; free -g | head -2 || true
    [[ -n "${HF_TOKEN:-}" ]] && echo "== HF_TOKEN set" || echo "== HF_TOKEN not set (downloads may be rate-limited)"
    echo "== download plan (dry run)"
    python scripts/download_data.py aramix-hq --shards "$HQ_SHARDS" --exclude "$HELDOUT" --out data/raw/hq --dry-run
    python scripts/download_data.py aramix-hq --shards "$HELDOUT" --out data/raw/hq_heldout --dry-run
    python scripts/download_data.py finepdfs-edu-ar --out data/raw/pdfedu --dry-run
    if [[ $WIKI == 1 ]]; then python scripts/download_data.py wikipedia-ar --out data/raw/wiki --dry-run; fi
    ;;
  data)
    plan
    check_selection
    python scripts/download_data.py aramix-hq --shards "$HQ_SHARDS" --exclude "$HELDOUT" --out data/raw/hq
    python scripts/download_data.py aramix-hq --shards "$HELDOUT" --out data/raw/hq_heldout
    python scripts/download_data.py finepdfs-edu-ar --out data/raw/pdfedu
    if [[ $WIKI == 1 ]]; then python scripts/download_data.py wikipedia-ar --out data/raw/wiki; fi

    SENT=$(( MEM_GB < 96 ? 5000000 : 12000000 ))   # SentencePiece sentence sample (RAM-bound)
    [ -f $TOK/meta.json ] || python scripts/train_tokenizer.py --parquet "data/raw/hq/*.parquet" \
        --docs 2000000 --english-docs 100000 --vocab-size 64000 --sentences "$SENT" --out $TOK

    python scripts/tokenize_corpus.py --inputs "data/raw/hq/*.parquet" --tokenizer $TOK --out data/tok/hq --workers "$WORKERS"
    python scripts/tokenize_corpus.py --inputs "data/raw/hq_heldout/*.parquet" --tokenizer $TOK --out data/tok/hq_heldout --workers "$WORKERS"
    python scripts/tokenize_corpus.py --inputs "data/raw/pdfedu/**/*.parquet" --tokenizer $TOK --out data/tok/pdfedu \
        --workers "$(( WORKERS < 8 ? WORKERS : 8 ))"
    if [[ $WIKI == 1 ]]; then
      python scripts/tokenize_corpus.py --inputs "data/raw/wiki/**/*.parquet" --tokenizer $TOK --out data/tok/wiki \
          --min-chars 300 --workers "$(( WORKERS < 7 ? WORKERS : 7 ))"
    fi
    python scripts/build_rows.py --spec configs/data/hq_phase1.yaml
    python scripts/build_rows.py --spec configs/data/hq_phase2.yaml
    epochs
    echo "== data ready. Raw parquet (data/raw) can be deleted now to free disk."
    ;;
  gen)    plan; $RUN --config configs/hq/gen.yaml         $BATCH --set train.tokens="$GEN_TOK" "${@:2}" ;;
  phase1) plan; $RUN --config configs/hq/disc_phase1.yaml $BATCH --set train.tokens="$P1_TOK"  "${@:2}" ;;
  phase2) plan; $RUN --config configs/hq/disc_phase2.yaml $BATCH --set train.tokens="$P2_TOK"  "${@:2}" ;;
  export) python scripts/export_hf.py --ckpt runs/hq/disc_phase2/final --tokenizer $TOK --out export/AraEdge-M-HQ ;;
  all)
    for s in data gen phase1 phase2 export; do
      echo "################ $s  ($(date))"
      bash "$0" "$s" "${@:2}"
    done
    ;;
  *) echo "usage: [BUDGET=10] [CUDA_VISIBLE_DEVICES=0,1] [WIKI=1] $0 {plan|preflight|data|gen|phase1|phase2|export|all} [--set key=value ...]"; exit 1 ;;
esac
