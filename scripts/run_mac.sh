#!/usr/bin/env bash
# run_mac.sh — chat with the looped + reasoning-adapted YuLan-Mini on Apple
# Silicon (M5-class, MPS). Self-contained: clones the repo, builds a venv,
# pulls the adapter from HF, then chats.
#
#   ./run_mac.sh                     # adapted looped model (HF adapter)
#   ./run_mac.sh --base-only         # unlooped baseline for comparison
#   ./run_mac.sh --temperature 0.7   # sampling instead of greedy
#
# The llama.cpp/GGUF route would need a loop-aware port (like PR #32588 for
# SenseNova-Loop); this runs transformers + peft on MPS instead.
set -euo pipefail
W="${W:-$HOME/yulan-loop-mac}"
REPO="${REPO:-https://github.com/dionaditya/yulan-loop.git}"
HF_REPO="${HF_REPO:-dionaditya/yulan-mini-loop-reasoning-lora}"
BASE="${BASE:-yulan-team/YuLan-Mini-Instruct}"
VENV="$W/.venv"

BASE_ONLY=0
EXTRA_ARGS=()
for a in "$@"; do
  [ "$a" = "--base-only" ] && BASE_ONLY=1 || EXTRA_ARGS+=("$a")
done

mkdir -p "$W"
[ -d "$W/yulan-loop/.git" ] || git clone "$REPO" "$W/yulan-loop" || {
  echo "clone failed — is the repo public? (or set REPO= with auth)"; exit 2; }
git -C "$W/yulan-loop" pull --ff-only >/dev/null 2>&1 || true

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch transformers==5.24.1 peft safetensors accelerate \
    "huggingface_hub[cli]" sentencepiece
fi
source "$VENV/bin/activate"

if [ "$BASE_ONLY" = "0" ]; then
  echo "fetching adapter from https://huggingface.co/$HF_REPO ..."
  hf download "$HF_REPO" --local-dir "$W/adapter-hf" --include \
    "adapter/*" "loop_gates.pt" "loop_config.json" README.md || \
    echo "WARN: adapter download failed — falling back to baseline"
  CKPT="$W/adapter-hf"
  [ -f "$CKPT/loop_config.json" ] || { echo "no loop_config.json — baseline only"; CKPT=""; }
else
  CKPT=""
fi

if [ -n "$CKPT" ]; then
  PYTHONPATH="$W/yulan-loop" python "$W/yulan-loop/scripts/chat_mac.py" \
    --base "$BASE" --ckpt "$CKPT" "${EXTRA_ARGS[@]}"
else
  PYTHONPATH="$W/yulan-loop" python "$W/yulan-loop/scripts/chat_mac.py" \
    --base "$BASE" "${EXTRA_ARGS[@]}"
fi