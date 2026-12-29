#!/usr/bin/env bash
# watchdog_yulan.sh — host-side monitor for the yulan-loop V100 run.
# Guards: chain died without CHAIN_END → terminate box; hard cap 6h → terminate;
# ssh flakiness tolerated (5 consecutive failures before acting).
# Bracketed pgrep patterns avoid self-matching the probe shell.
set -uo pipefail
HOST=66.172.10.153
IID=aaa78e8e-03a8-11f2-bb3c-e336be8749b9
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 riftuser@$HOST"
set -a; . /root/.cloudrift_env; set +a
API="https://api.cloudrift.ai/api/v1"
TG=/root/tools/tg.sh
START=$(date +%s)
CAP_MIN=360            # 6h hard cap
SSH_FAILS=0

terminate() {
  curl -s -X POST "$API/instances/terminate" -H "X-API-KEY: $CLOUDRIFT_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$IID\"]}}}" >/dev/null
  sleep 5
  curl -s -X POST "$API/instances/list" -H "X-API-KEY: $CLOUDRIFT_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"version\":\"~upcoming\",\"data\":{\"selector\":{\"ById\":[\"$IID\"]}}}" | \
    python3 -c 'import json,sys; i=json.load(sys.stdin)["data"]["instances"]; print(i[0].get("status"), i[0].get("resources_released")) if i else print("gone")' 2>/dev/null
}

while true; do
  sleep 300
  EL=$(( ($(date +%s) - START) / 60 ))

  if ! $SSH 'true' 2>/dev/null; then
    SSH_FAILS=$((SSH_FAILS + 1))
    echo "$(date -u +%T) ssh fail $SSH_FAILS/5 (${EL}min)"
    if [ "$SSH_FAILS" -ge 5 ]; then
      $TG "yulan-loop watchdog: 5 consecutive ssh failures at ${EL}min — terminating box $IID"
      terminate; break
    fi
    continue
  fi
  SSH_FAILS=0

  if $SSH 'grep -q CHAIN_END ~/yulan-loop/logs/chain.log 2>/dev/null'; then
    $TG "yulan-loop watchdog: CHAIN_END at ${EL}min — terminating box"
    RC=$(terminate); echo "terminated: $RC"
    $TG "instance terminated ($RC)" 2>/dev/null
    break
  fi

  if ! $SSH 'pgrep -f "launch[_]inner|run_chain[_]yulan|train_loop[_]lora|prepare[_]data|eval[_]gsm8k|setup[_]yulan" >/dev/null 2>&1'; then
    $TG "yulan-loop watchdog: chain dead at ${EL}min without CHAIN_END — terminating box $IID"
    RC=$(terminate); echo "terminated: $RC"
    break
  fi

  if [ "$EL" -ge "$CAP_MIN" ]; then
    $TG "yulan-loop watchdog: hard cap ${EL}min reached — terminating box"
    RC=$(terminate); echo "terminated: $RC"
    break
  fi
  echo "$(date -u +%T) alive ${EL}min | $($SSH 'tail -1 ~/yulan-loop/logs/chain.log 2>/dev/null | cut -c1-90' 2>/dev/null)"
done