#!/usr/bin/env bash
# setup_yulan.sh — one-shot env build on a CloudRift RTX 4090 (24 GB) box.
# Pins mirror the proven snl-loop-lora 4090 setup (torch 2.11 + cu130, R580 driver).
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
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -q "transformers==5.24.1" "accelerate>=1.11,<2" "safetensors>=0.8,<1" \
  peft datasets zstandard "huggingface_hub[cli]" sentencepiece hf_transfer pillow psutil numpy
python -m pip install -q bitsandbytes || echo "WARN: bitsandbytes install failed"
python - <<'PY'
import torch, transformers, peft, importlib.util
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("cap", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "none")
print("transformers", transformers.__version__, "peft", peft.__version__)
print("bnb", importlib.util.find_spec("bitsandbytes") is not None)
PY
echo "== setup done $(date -u +%FT%TZ) =="