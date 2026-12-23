#!/usr/bin/env bash
# One-time environment setup on the GPU server (Linux, CUDA 12.x driver). Creates ./.venv (no system changes).
#   bash scripts/setup_server.sh                 # re-run safely; for a clean start: rm -rf .venv first
# Works from a conda shell too: the venv is built from `python3` (or PYTHON=/path/to/python3.11).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
CUDA_WHL=${CUDA_WHL:-cu124}          # match the server's driver: cu121 / cu124 / cu126 ...

$PY -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_WHL}"
# one resolver run for everything, so nothing upgrades huggingface_hub past what transformers allows
pip install -e ".[flash,hf,dev,data,eval]"
pip check || echo "WARNING: pip check reported conflicts (see above)"

python - <<'EOF'
import torch, flashdeberta, triton
print("torch", torch.__version__, "| triton", triton.__version__, "| CUDA", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i), f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB")
EOF

# Correctness: all unit tests + FlashDeBERTa (packed, Triton) vs transformers eager on the same weights,
# on the configured GPU (scripts/server.env, GPU 2) so other users' busy GPUs are not touched.
source scripts/gpus.sh
pick_gpus 1 || echo "WARNING: the test GPU is busy; the GPU test may run out of memory"
python -m pytest -q tests
echo "Setup OK. Activate with: source .venv/bin/activate"
