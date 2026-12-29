#!/usr/bin/env bash
# run_chain_yulan.sh — on-box pipeline, TWO training arms on one box:
#   arm A "trained-looped":  gated loops [28,56) x2 + LFM3 reasoning, no noise
#   arm B "looped-diffusion": same + Gaussian noise on final hidden (diffusion sched)
# Stages: data (shared) → smoke → train A → train B → 3-way eval → upload A+B.
# tmux-safe, sentinel-per-stage, tg reports. Whole samples only — over-length
# samples are dropped, never truncated.
set -uo pipefail
W="${W:-$HOME/yulan-loop}"
LOG="$W/logs/chain.log"
mkdir -p "$W/logs" "$W/data" "$W/out"
cd "$W" || exit 2
exec > >(tee -a "$LOG") 2>&1

say() { echo "$(date -u +%FT%TZ) $*"; }
tg() { "$W/scripts/tg.sh" "$*" 2>/dev/null || true; }

source "$W/.venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$W/.hf"
export HF_HUB_ENABLE_HF_TRANSFER=1
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"

MODEL_ID="${MODEL_ID:-yulan-team/YuLan-Mini-Instruct}"
WINDOW="${WINDOW:-4096}"          # V100 sm_70: no flash-attn for transformers-5;
                                   # SDPA math backend materializes fp32 attention
                                   # matrices (~15GB transient at 8k) → OOM. 4k is safe.
MIN_TOKENS="${MIN_TOKENS:-512}"
ROWS_PER_SOURCE="${ROWS_PER_SOURCE:-4000}"
VALID_ROWS="${VALID_ROWS:-200}"
MAX_STEPS="${MAX_STEPS:-150}"      # per arm
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LR="${LR:-1e-4}"
EVAL_EVERY="${EVAL_EVERY:-50}"
SAVE_EVERY="${SAVE_EVERY:-100}"
NOISE_SIGMA_B="${NOISE_SIGMA_B:-0.1}"   # arm B experiment knob
EVAL_LIMIT="${EVAL_LIMIT:-150}"
HF_REPO_A="${HF_REPO_A:-dionaditya/yulan-mini-loop-reasoning-lora}"
HF_REPO_B="${HF_REPO_B:-dionaditya/yulan-mini-loop-diffusion-lora}"
OUT_A="$W/out/arm-looped"
OUT_B="$W/out/arm-diffusion"

run_train() {  # $1=sigma $2=steps $3=outdir $4=logfile $5=eval_every $6=save_every
  python -u scripts/train_loop_lora.py \
    --base "$MODEL_ID" --data "$W/data/train.jsonl" \
    --loops 2 --loop-start 28 --loop-end 56 --mode gated \
    --noise-sigma "$1" --noise-mode diffusion \
    --4bit --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR" \
    --window "$WINDOW" --min-tokens "$MIN_TOKENS" \
    --steps "$2" --grad-accum "$GRAD_ACCUM" \
    --eval-every "$5" --save-every "$6" --out "$3" > "$4" 2>&1
}

say "=== chain start (host $(hostname)) ==="
tg "YuLan-Mini 2-arm looped reasoning run started
window ${WINDOW} (no truncation) | ${MAX_STEPS} steps/arm x accum ${GRAD_ACCUM}
arm A: gated loops [28,56) x2, no noise | arm B: + Gaussian diffusion noise
data: LFM3 21-source suite | box: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo '?')"

# ---------------------------------------------------------------- 1. data ---
say "stage data: rows/source=$ROWS_PER_SOURCE window=$WINDOW min_tokens=$MIN_TOKENS"
if [ "${SKIP_DATA:-0}" = "1" ] && [ -s "$W/data/manifest.json" ]; then
  say "SKIP_DATA=1 and manifest present -> reusing"
  DATA_RC=0
else
  python -u scripts/prepare_data.py --tokenizer "$MODEL_ID" --out-dir "$W/data" \
    --suite lfm3 --rows-per-source "$ROWS_PER_SOURCE" --valid-rows "$VALID_ROWS" \
    --max-len "$WINDOW" > "$W/logs/prepare.log" 2>&1
  DATA_RC=$?
fi
say "CHAIN_DATA_EXIT=$DATA_RC"
[ "$DATA_RC" = "0" ] || { tg "DATA STAGE FAILED rc=$DATA_RC"; say "CHAIN_END"; exit "$DATA_RC"; }
python - "$W/data/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(f"data: train={m['train_rows']} valid={m['valid_rows']} "
      f"tokens={m['train_tokens']/1e6:.1f}M loss={m['train_loss_tokens']/1e6:.1f}M "
      f"build={m['build_seconds']}s")
PY

# --------------------------------------------------------------- 2. smoke ---
say "stage smoke: 6 steps @ window=$WINDOW (measures tok/s + peak VRAM)"
run_train 0 6 "$W/out/smoke" "$W/logs/smoke.log" 0 0
SMOKE_RC=$?
if [ "$SMOKE_RC" != "0" ] && [ "$WINDOW" != "8192" ]; then
  say "smoke failed at window=$WINDOW (rc=$SMOKE_RC) — falling back to 8192"
  WINDOW=8192
  run_train 0 6 "$W/out/smoke" "$W/logs/smoke.log" 0 0
  SMOKE_RC=$?
fi
say "CHAIN_SMOKE_EXIT=$SMOKE_RC"
SMOKE_LINE=$(grep -oE "step 6/6.*" "$W/logs/smoke.log" | tail -1)
say "smoke: ${SMOKE_LINE:-no progress line}"
tg "smoke done (rc=$SMOKE_RC) window=$WINDOW
${SMOKE_LINE:-no progress line}"
if [ "$SMOKE_RC" != "0" ]; then
  tg "SMOKE FAILED — tail:
$(tail -15 "$W/logs/smoke.log")"
  say "CHAIN_END"; exit "$SMOKE_RC"
fi

# ------------------------------------------------- 3. train arm A (looped) ---
say "stage train-A: $MAX_STEPS steps, gated loops, NO noise"
run_train 0 "$MAX_STEPS" "$OUT_A" "$W/logs/train_a.log" "$EVAL_EVERY" "$SAVE_EVERY"
RC_A=$?
say "CHAIN_TRAIN_A_EXIT=$RC_A"
tail -3 "$W/logs/train_a.log"
tg "train-A finished (rc=$RC_A)
$(grep -oE 'step [0-9]+/[0-9]+.*' "$W/logs/train_a.log" | tail -2)"

# ------------------------------------------ 4. train arm B (looped+diffusion) ---
say "stage train-B: $MAX_STEPS steps, gated loops + Gaussian noise sigma=$NOISE_SIGMA_B (diffusion)"
run_train "$NOISE_SIGMA_B" "$MAX_STEPS" "$OUT_B" "$W/logs/train_b.log" "$EVAL_EVERY" "$SAVE_EVERY"
RC_B=$?
say "CHAIN_TRAIN_B_EXIT=$RC_B"
tail -3 "$W/logs/train_b.log"
tg "train-B finished (rc=$RC_B)
$(grep -oE 'step [0-9]+/[0-9]+.*' "$W/logs/train_b.log" | tail -2)"

# -------------------------------------------------------------- 5. eval 3-way ---
say "stage eval: gsm8k test ($EVAL_LIMIT) + NLL probe — baseline / looped / diffusion"
python -u scripts/eval_gsm8k.py --base "$MODEL_ID" --ckpt "$OUT_A" --limit "$EVAL_LIMIT" \
  --probe --out "$OUT_A/eval_gsm8k.json" > "$W/logs/eval_a.log" 2>&1
EVAL_A_RC=$?
python -u scripts/eval_gsm8k.py --base "$MODEL_ID" --ckpt "$OUT_B" --limit "$EVAL_LIMIT" \
  --probe --out "$OUT_B/eval_gsm8k.json" > "$W/logs/eval_b.log" 2>&1
EVAL_B_RC=$?
say "CHAIN_EVAL_EXIT=$EVAL_A_RC/$EVAL_B_RC"
# merge into one 3-way report (baseline from run A)
python - <<'PY'
import json
from pathlib import Path
a = json.loads(Path("out/arm-looped/eval_gsm8k.json").read_text())
b = json.loads(Path("out/arm-diffusion/eval_gsm8k.json").read_text())
merged = {"note": "3-way mini-benchmark: gsm8k test exact match + fixed-text NLL probe",
          "baseline": a.get("baseline"),
          "trained_loop": {"accuracy": b.get("adapted", {}).get("accuracy"),
                           **{k: v for k, v in b.get("adapted", {}).items() if k != "accuracy"}},
          "_looped_arm": a.get("adapted"), "_diffusion_arm": b.get("adapted")}
Path("out/benchmark_3way.json").write_text(json.dumps(merged, indent=2))
for k in ("baseline", "_looped_arm", "_diffusion_arm"):
    r = merged.get(k) or {}
    if r:
        print(f"{k}: acc={r.get('accuracy')} correct={r.get('correct')}/{r.get('total')} "
              f"ppl={r.get('probe_ppl')}")
PY
cp "$W/logs/eval_a.log" "$OUT_A/eval_gsm8k.log" 2>/dev/null || true
cp "$W/logs/eval_b.log" "$OUT_B/eval_gsm8k.log" 2>/dev/null || true
cp "$W/out/benchmark_3way.json" "$W/out/" 2>/dev/null || true

# -------------------------------------------------------------- 6. upload ---
say "stage upload: HF repos A + B"
HF_REPO="$HF_REPO_A" ADAPTER_DIR="$OUT_A" MODEL_ID="$MODEL_ID" WINDOW="$WINDOW" \
NOISE_SIGMA=0 NOISE_MODE=off bash scripts/upload_hf_yulan.sh > "$W/logs/upload_a.log" 2>&1
UP_A=$?
HF_REPO="$HF_REPO_B" ADAPTER_DIR="$OUT_B" MODEL_ID="$MODEL_ID" WINDOW="$WINDOW" \
NOISE_SIGMA="$NOISE_SIGMA_B" NOISE_MODE=diffusion bash scripts/upload_hf_yulan.sh > "$W/logs/upload_b.log" 2>&1
UP_B=$?
say "CHAIN_UPLOAD_EXIT=$UP_A/$UP_B"
tail -2 "$W/logs/upload_a.log"; tail -2 "$W/logs/upload_b.log"
say "CHAIN_END"
tg "CHAIN END (uploads rc=$UP_A/$UP_B)
repos: https://huggingface.co/$HF_REPO_A
       https://huggingface.co/$HF_REPO_B
$(python -c "import json;r=json.load(open('$W/out/benchmark_3way.json'));print('baseline acc', (r.get('baseline') or {}).get('accuracy'));print('looped acc', (r.get('_looped_arm') or {}).get('accuracy'));print('diffusion acc', (r.get('_diffusion_arm') or {}).get('accuracy'))" 2>/dev/null)"