# GPU selection shared by all scripts (source me):   source scripts/gpus.sh; pick_gpus "${NGPU:-all}"
#   1. CUDA_VISIBLE_DEVICES from the environment, if set
#   2. otherwise DEFAULT_GPUS from scripts/server.env (this server: GPU 2)
#   3. DEFAULT_GPUS=auto: the idle GPUs (memory.used < FREE_MB)
# pick_gpus N keeps the first N of those (N=all keeps them all), exports CUDA_VISIBLE_DEVICES, sets NGPU,
# and returns 1 if a chosen GPU is busy or there are fewer than N. batch_args prints the trainer overrides
# that keep TOK_PER_STEP tokens per optimiser step for this GPU count.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
[[ -f "$_here/server.env" ]] && source "$_here/server.env"
TOK_PER_STEP=${TOK_PER_STEP:-1280000}
MICRO_TOKENS=${MICRO_TOKENS:-160000}
PHASE2_MICRO_TOKENS=${PHASE2_MICRO_TOKENS:-128000}
FREE_MB=${FREE_MB:-2000}
# variable-length packed rows fragment the CUDA caching allocator (seen as "reserved but unallocated" OOMs)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

_gpu_used_mb() {  # memory.used (MiB) of GPU index $1, empty if unknown
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v i="$1" '$1 == i {print $2 + 0}'
}

pick_gpus() {
  local want=${1:-all} list n used g busy=0
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    list=$CUDA_VISIBLE_DEVICES
  elif [[ -n "${DEFAULT_GPUS:-}" && ${DEFAULT_GPUS} != auto ]]; then
    list=$DEFAULT_GPUS
  elif command -v nvidia-smi >/dev/null 2>&1; then
    list=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
           | awk -F', *' -v m="$FREE_MB" '$2 + 0 < m {print $1}' | paste -sd, -)
  else
    NGPU=1
    return 0
  fi
  n=$(echo "$list" | tr ',' '\n' | grep -c . || true)
  [[ $want == all ]] && want=$n
  if (( want < 1 || n < want )); then
    echo "ERROR: need ${want} GPU(s) but ${n} configured (GPUs: ${list:-none}). Set CUDA_VISIBLE_DEVICES=... or DEFAULT_GPUS in scripts/server.env." >&2
    return 1
  fi
  CUDA_VISIBLE_DEVICES=$(echo "$list" | tr ',' '\n' | grep . | head -n "$want" | paste -sd, -)
  export CUDA_VISIBLE_DEVICES
  NGPU=$want
  for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
    used=$(_gpu_used_mb "$g")
    if [[ -n "$used" && "$used" -ge "$FREE_MB" ]]; then
      echo "WARNING: GPU $g already has ${used} MiB in use by another process." >&2
      busy=1
    fi
  done
  echo "[gpus] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (NGPU=${NGPU})" >&2
  if (( busy )); then
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv >&2 || true
    return 1
  fi
  return 0
}

batch_args() {  # trainer overrides: same tokens/step for any GPU count.  batch_args [micro_tokens]
  local accum micro=${1:-$MICRO_TOKENS}
  (( micro > MICRO_TOKENS )) && micro=$MICRO_TOKENS
  accum=$(awk -v t="$TOK_PER_STEP" -v g="$NGPU" -v m="$micro" 'BEGIN{a=int(t/(g*m)+0.5); print (a<1?1:a)}')
  echo "--set train.grad_accum=${accum} --set data.micro_batch_tokens=${micro}"
}
