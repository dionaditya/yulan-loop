#!/usr/bin/env bash
# run_mix_trainA.sh — looped YuLan-Mini fine-tune on the MIX:
#   LFM3 22-source reasoning suite (assistant-only loss, no truncation)
#   + deepweb corpus raw chunks (full-sequence loss, no truncation)
# Fresh gated loop from base (gate init 0), QLoRA r32, window 4k.
set -uo pipefail
W="$HOME/yulan-loop"
cd "$W"
source "$W/.venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$W/.hf"
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"

MODEL_ID="yulan-team/YuLan-Mini-Instruct"
WINDOW=4096
MIN_TOKENS=512
STEPS=1000
GRAD_ACCUM=4
LORA_R=32
LORA_ALPHA=64
LR=1e-4
OUT="$W/out/mix-looped"
HF_REPO="dionaditya/yulan-mini-loop-mix-lora"
DATA="$W/data-mix"                  # dir: lfm3-train.jsonl + corpus-deepweb-train.jsonl
VALID="$W/data-valid/corpus-deepweb-valid.jsonl"

mkdir -p "$W/logs" "$OUT"
echo "=== mix train-A start $(date -u +%FT%TZ) ==="

python -u scripts/train_loop_lora.py \
  --base "$MODEL_ID" --data "$DATA" \
  --loops 2 --loop-start 28 --loop-end 56 --mode gated \
  --noise-sigma 0 --noise-mode off \
  --4bit --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR" \
  --window "$WINDOW" --min-tokens "$MIN_TOKENS" \
  --steps "$STEPS" --grad-accum "$GRAD_ACCUM" \
  --eval-every 0 --save-every 250 --out "$OUT" > "$W/logs/mixA.log" 2>&1
TRAIN_RC=$?
echo "=== train-A exit=$TRAIN_RC $(date -u +%FT%TZ) ==="
tail -3 "$W/logs/mixA.log"
if [ "$TRAIN_RC" != "0" ]; then echo "TRAIN FAILED rc=$TRAIN_RC"; echo "MIXA_DONE status=failed"; exit "$TRAIN_RC"; fi

# eval: gsm8k-style 60 + held-out corpus NLL probe + samples
echo "=== eval $(date -u +%FT%TZ) ==="
python -u scripts/eval_gsm8k.py --base "$MODEL_ID" --ckpt "$OUT" --limit 60 --samples 8 \
  --out "$OUT/eval_gsm8k.json" > "$OUT/eval_gsm8k.log" 2>&1 || echo "eval rc=$?"
python -u scripts/nll_probe.py --base "$MODEL_ID" --ckpt "$OUT" \
  --data "$VALID" --out "$OUT/nll_probe.json" > "$OUT/nll_probe.log" 2>&1 || echo "nll rc=$?"
python -u scripts/sample_gen.py "$OUT" "$OUT/samples.json" > "$OUT/samples.log" 2>&1 || echo "samples rc=$?"
tail -3 "$OUT/eval_gsm8k.log" 2>/dev/null
cat "$OUT/nll_probe.json" 2>/dev/null

# upload adapter + gates + config + README (+ extras)
echo "=== upload $(date -u +%FT%TZ) ==="
HF_REPO="$HF_REPO" ADAPTER_DIR="$OUT" MODEL_ID="$MODEL_ID" WINDOW="$WINDOW" \
  NOISE_SIGMA=0 NOISE_MODE=off bash scripts/upload_hf_yulan.sh 2>&1 | tail -3
for f in samples.json nll_probe.json eval_gsm8k.json; do
  [ -f "$OUT/$f" ] && hf upload "$HF_REPO" "$OUT/$f" "$f" --repo-type model 2>&1 | tail -1
done
echo "=== MIXA_DONE repo=https://huggingface.co/$HF_REPO $(date -u +%FT%TZ) ==="