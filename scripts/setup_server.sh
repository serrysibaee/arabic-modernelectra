#!/usr/bin/env bash
# One-time environment setup on the GPU server (Linux, CUDA 12.x driver).
#   bash scripts/setup_server.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
CUDA_WHL=${CUDA_WHL:-cu124}          # match the server's driver: cu121 / cu124 / cu126 ...

$PY -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_WHL}"
pip install -e ".[flash,hf,dev]"
pip install datasets wandb

python - <<'EOF'
import torch, flashdeberta, triton
print("torch", torch.__version__, "| triton", triton.__version__, "| CUDA", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i), f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB")
EOF

# Correctness: all unit tests + FlashDeBERTa (packed, Triton) vs transformers eager on the same weights.
python -m pytest -q tests
echo "Setup OK. Activate with: source .venv/bin/activate"
