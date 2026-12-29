#!/usr/bin/env bash
# setup_yulan.sh — env build on a CloudRift GPU box (V100 32GB or 4090 24GB).
# V100 pins (proven in lfm25-v100-qlora): torch 2.7.1 + cu126 (cu128/129 wheels
# drop Volta sm_70), fp16 compute (no native bf16 on sm_70), SDPA/eager attention,
# bitsandbytes NF4 4-bit. transformers pinned to 5.24.1 (the version the
# LoopedLlama wrapper is verified on; 5.26+ churns masking/attention APIs).
set -Eeuo pipefail
W="${W:-$HOME/yulan-loop}"
VENV="$W/.venv"
LOG="$W/logs/setup.log"
mkdir -p "$W/logs"
exec > >(tee -a "$LOG") 2>&1
echo "== setup $(date -u +%FT%TZ) =="
command -v python3 >/dev/null || { echo "FATAL: no python3"; exit 2; }
if [ ! -x "$VENV/bin/pip" ]; then
  sudo apt-get update -qq >/dev/null 2>&1 || true
  sudo apt-get install -y -qq python3-venv python3-pip >/dev/null 2>&1 || true
  python3 -m venv --clear "$VENV" || { echo "FATAL: venv creation failed"; exit 2; }
fi
source "$VENV/bin/activate"
python -m pip install --upgrade -q pip wheel setuptools
# cu126 wheels: keep Volta (sm_70) kernels; also fine on sm_89 (4090)
python -m pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -q "transformers==5.24.1" "accelerate>=1.11,<2" "safetensors>=0.8,<1" \
  peft datasets zstandard "huggingface_hub[cli]" sentencepiece hf_transfer pillow psutil numpy
python -m pip install -q bitsandbytes || echo "WARN: bitsandbytes install failed"
python - <<'PY'
import torch, transformers, peft, importlib.util
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
print("device", name, "cap", cap)
if torch.cuda.is_available():
    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    print("fp16 matmul ok:", (a @ a).shape)
    print("bf16 supported:", torch.cuda.is_bf16_supported(),
          "(V100: False → trainer auto-selects fp16)")
print("transformers", transformers.__version__, "peft", peft.__version__)
print("bnb", importlib.util.find_spec("bitsandbytes") is not None)
PY
echo "== setup done $(date -u +%FT%TZ) =="