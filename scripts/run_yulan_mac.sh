#!/usr/bin/env bash
# run_yulan_mac.sh — one-shot setup + chat for Apple Silicon (M5/MPS).
#
# Usage (from inside a clone of https://github.com/dionaditya/yulan-loop):
#   bash scripts/run_yulan_mac.sh                          # interactive chat
#   bash scripts/run_yulan_mac.sh --prompt "why is the sky blue?" --max-new 128
#
# First run creates ~/.venvs/yulan-mac (torch+MPS, transformers 5.24.1, peft)
# and auto-downloads the adapter from HF (dionaditya/yulan-mini-loop-reasoning-lora)
# into ~/.cache/yulan-loop-adapter/. ~5 GB disk for the base model cache.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO_ID="dionaditya/yulan-mini-loop-reasoning-lora"
VENV="${YULAN_VENV:-$HOME/.venvs/yulan-mac}"

if [ ! -x "$VENV/bin/python" ]; then
  echo "=== creating venv $VENV ==="
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  # transformers pinned: LoopedLlama is built against the 5.x API
  "$VENV/bin/pip" install -q torch transformers==5.24.1 peft huggingface_hub
fi

echo "=== launching looped YuLan-Mini ($REPO_ID) ==="
exec "$VENV/bin/python" scripts/chat_mac.py --hf "$REPO_ID" "$@"