#!/usr/bin/env bash
# watcher_mix.sh — sentinel-based watcher for the mix run.
# Keys off the MIXA_DONE sentinel in chain.log (NOT pgrep — the escaped-pipe
# pgrep bug false-fired terminate on a healthy run last time).
set -u
HOST=$(python3 -c "import json; print(json.load(open('/tmp/mix_box.json'))['host'])")
IID=$(python3 -c "import json; print(json.load(open('/tmp/mix_box.json'))['iid'])")
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 riftuser@$HOST"
CAP_SECONDS=$((15 * 3600))   # hard budget cap: 15h regardless of state
START=$(date +%s)

echo "=== watcher mix start $(date -u +%FT%TZ) host=$HOST iid=$IID ==="
DONE=0
while true; do
  M=$($SSH 'grep -c MIXA_DONE ~/yulan-loop/logs/chain.log 2>/dev/null' 2>/dev/null || echo "")
  if [ "$M" != "" ] && [ "$M" != "0" ]; then DONE=1; break; fi
  ELAPSED=$(( $(date +%s) - START ))
  if [ "$ELAPSED" -gt "$CAP_SECONDS" ]; then
    echo "=== BUDGET CAP ${ELAPSED}s reached — terminating box (save-every 250 kept partials) ==="
    break
  fi
  sleep 60
done

echo "=== pipeline state $(date -u +%FT%TZ) ==="
$SSH 'tail -8 ~/yulan-loop/logs/chain.log 2>/dev/null; echo ---TRAIN---; grep -E "step .*loss" ~/yulan-loop/logs/mixA.log 2>/dev/null | tail -3; echo ---EVAL---; cat ~/yulan-loop/out/mix-looped/eval_gsm8k.json 2>/dev/null | head -c 300; echo; echo ---NLL---; cat ~/yulan-loop/out/mix-looped/nll_probe.json 2>/dev/null' 2>&1 | head -30

if [ "$DONE" = "1" ]; then
  HF=$(curl -s -o /dev/null -w "%{http_code}" "https://huggingface.co/api/models/dionaditya/yulan-mini-loop-mix-lora")
  echo "=== HF check dionaditya/yulan-mini-loop-mix-lora -> http $HF ==="
fi

echo "=== TERMINATING BOX $(date -u +%FT%TZ) ==="
set -a; . /root/.cloudrift_env; set +a
curl -s -X POST "https://api.cloudrift.ai/api/v1/instances/terminate" \
  -H "X-API-KEY: $CLOUDRIFT_API_KEY" -H "Content-Type: application/json" \
  -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$IID\"]}}}" | head -c 250
echo
echo "=== WATCHER COMPLETE $(date -u +%FT%TZ) ==="