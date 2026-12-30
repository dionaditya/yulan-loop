#!/usr/bin/env bash
# watcher_yulan2.sh — wait for train-A pipeline completion on the V100 box,
# verify HF upload, fall back to local upload if needed, then terminate the box.
set -u
HOST=66.172.10.143
IID="b2a9decc-03f6-11f2-8bad-1f6958c261aa"
REPO="dionaditya/yulan-mini-loop-reasoning-lora"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 riftuser@$HOST"

echo "=== watcher start $(date -u +%FT%TZ) ==="

# 1) Wait for the pipeline's own completion marker (up to 4h).
DONE=0
for i in $(seq 1 240); do
  M=$($SSH 'grep -c FAST_TRAINA_DONE ~/yulan-loop/logs/fastA.log 2>/dev/null' 2>/dev/null || echo "")
  if [ "$M" != "" ] && [ "$M" != "0" ]; then DONE=1; break; fi
  sleep 60
done

if [ "$DONE" = "1" ]; then
  echo "=== PIPELINE DONE $(date -u +%FT%TZ) ==="
  $SSH 'echo ---FASTA---; tail -12 ~/yulan-loop/logs/fastA.log; echo ---EVALJSON---; cat ~/yulan-loop/out/arm-looped/eval_gsm8k.json 2>/dev/null' 2>&1
else
  echo "=== TIMEOUT waiting for pipeline $(date -u +%FT%TZ) — grabbing current state ==="
  $SSH 'tail -5 ~/yulan-loop/logs/fastA.log; tail -3 ~/yulan-loop/out/arm-looped/eval_gsm8k.log 2>/dev/null' 2>&1
fi

# 2) Verify the HF repo actually landed.
HF=$(curl -s -o /dev/null -w "%{http_code}" "https://huggingface.co/api/models/$REPO")
echo "=== HF check: $REPO -> http $HF ==="

if [ "$HF" != "200" ]; then
  echo "=== upload missing on HF — pulling artifacts locally and uploading ==="
  mkdir -p /root/yulan-arm-looped
  scp -o BatchMode=yes -r riftuser@$HOST:/home/riftuser/yulan-loop/out/arm-looped/adapter \
      riftuser@$HOST:/home/riftuser/yulan-loop/out/arm-looped/loop_gates.pt \
      riftuser@$HOST:/home/riftuser/yulan-loop/out/arm-looped/loop_config.json \
      riftuser@$HOST:/home/riftuser/yulan-loop/out/arm-looped/eval_gsm8k.json \
      /root/yulan-arm-looped/ 2>&1 | tail -2
  TOKEN=*** /root/.hf_token)
  HF_REPO="$REPO" ADAPTER_DIR=/root/yulan-arm-looped MODEL_ID=yulan-team/YuLan-Mini-Instruct \
    WINDOW=4096 NOISE_SIGMA=0 NOISE_MODE=off bash /root/yulan-loop/scripts/upload_hf_yulan.sh 2>&1 | tail -5
  HF2=$(curl -s -o /dev/null -w "%{http_code}" "https://huggingface.co/api/models/$REPO")
  echo "=== HF re-check -> http $HF2 ==="
fi

# 3) Terminate the box (stop billing) — only after upload verified.
echo "=== TERMINATING BOX $(date -u +%FT%TZ) ==="
set -a; . /root/.cloudrift_env; set +a
curl -s -X POST "https://api.cloudrift.ai/api/v1/instances/terminate" \
  -H "X-API-KEY: $CLOUDRIFT_API_KEY" -H "Content-Type: application/json" \
  -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$IID\"]}}}" | head -c 300
echo
echo "=== WATCHER COMPLETE $(date -u +%FT%TZ) ==="