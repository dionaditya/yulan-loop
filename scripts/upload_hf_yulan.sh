#!/usr/bin/env bash
# upload_hf_yulan.sh — publish adapter + gates + loop config + eval to HF.
# Env: HF_REPO, ADAPTER_DIR, MODEL_ID, WINDOW, NOISE_SIGMA, NOISE_MODE
set -euo pipefail
: "${HF_REPO:?set HF_REPO}"
: "${ADAPTER_DIR:?set ADAPTER_DIR}"
MODEL_ID="${MODEL_ID:-yulan-team/YuLan-Mini-Instruct}"
WINDOW="${WINDOW:-16384}"
NOISE_SIGMA="${NOISE_SIGMA:-0}"
NOISE_MODE="${NOISE_MODE:-off}"
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"
[ -n "${HF_TOKEN:-}" ] || { echo "no HF token"; exit 2; }

cd "$ADAPTER_DIR"

# model card (overwrite: reflects this run)
EVAL_LINE=""
if [ -f eval_gsm8k.json ]; then
  EVAL_LINE=$(python - <<'PY'
import json
r = json.load(open("eval_gsm8k.json"))
parts = []
for k in ("baseline", "adapted"):
    if k in r:
        parts.append(f"{k}: {r[k]['correct']}/{r[k]['total']} = {r[k]['accuracy']:.3f}")
print(" | ".join(parts))
PY
)
fi
cat > README.md <<EOF
---
license: mit
base_model: $MODEL_ID
base_model_relation: adapter
library_name: peft
tags:
- looped-transformer
- reasoning
- yulan-mini
- lora
---

# YuLan-Mini looped + reasoning-adapted (gated LoRA, noise experiment)

Looped-transformer adaptation of **$MODEL_ID**: physical layers 28..55 executed
twice with shared weights (Nanbeige/SenseNova-style), gated residual mode
(gate init 0 → starts bit-identical to the unlooped base), trained on the
LFM3 21-source reasoning suite (frontier CoT: claude-opus reasoning,
SmartCode-Fable distill, CoT math/physics/code, codeforces CoT, …) with
assistant-only loss. Whole samples only — never truncated (window $WINDOW,
min 512 tokens, over-length dropped and counted).

**Experiment:** Gaussian noise on the final hidden state during training
(sigma_max=$NOISE_SIGMA, $NOISE_MODE schedule: per-forward t ~ U(0,1));
noise is training-only — inference is clean.

gsm8k-test exact match ($([ -f eval_gsm8k.json ] && echo "from eval_gsm8k.json" || echo "not run")): $EVAL_LINE

## Usage

\`\`\`python
from transformers import AutoTokenizer
from peft import PeftModel
from yulan_loop import LoopedLlama  # github.com/dionaditya/yulan-loop

tok = AutoTokenizer.from_pretrained("$MODEL_ID")
m = LoopedLlama.from_pretrained("$MODEL_ID", num_loops=2, loop_start=28,
                                loop_end=56, gate_mode="gated")
m = PeftModel.from_pretrained(m, "this-repo/adapter")
# + copy loop_gates.pt tensors into m.loop_gates (see scripts/chat_mac.py)
\`\`\`

Files: \`adapter/\` (peft LoRA r32 α64), \`loop_gates.pt\`, \`loop_config.json\`,
\`eval_gsm8k.json\` (if present).
EOF

# upload only the final artifacts (never ckpt-* intermediates)
hf upload "$HF_REPO" adapter adapter --repo-type model
hf upload "$HF_REPO" loop_gates.pt loop_gates.pt --repo-type model
hf upload "$HF_REPO" loop_config.json loop_config.json --repo-type model
hf upload "$HF_REPO" README.md README.md --repo-type model
[ -f eval_gsm8k.json ] && hf upload "$HF_REPO" eval_gsm8k.json eval_gsm8k.json --repo-type model
[ -f eval_gsm8k.log ] && hf upload "$HF_REPO" eval_gsm8k.log eval_gsm8k.log --repo-type model
echo "uploaded to https://huggingface.co/$HF_REPO"