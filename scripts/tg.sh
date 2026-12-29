#!/usr/bin/env bash
# tg.sh — send a plain-text Telegram message to the user's chat.
# Token: ~/.tg_token (mode 600) — never pass it in argv; command lines show in ps.
# Usage: ./tg.sh "message text"   (multi-line OK; always plain text)
# Exit codes: 0 = sent; 2 = token file missing/empty; 3 = curl failed; 4 = API refused.
set -uo pipefail
TOKFILE="${TG_TOKEN_FILE:-$HOME/.tg_token}"
CHAT="${TG_CHAT_ID:-8636214214}"   # = platforms.telegram.home_channel.chat_id in ~/.hermes/config.yaml

[ -s "$TOKFILE" ] || { echo "tg.sh: $TOKFILE missing or empty - message NOT sent" >&2; exit 2; }
TOK=$(cat "$TOKFILE")

resp=$(curl -sS -m 30 -X POST "https://api.telegram.org/bot${TOK}/sendMessage" \
  --data-urlencode "text=$*" \
  -d "chat_id=${CHAT}" \
  -d "parse_mode=" -d "disable_web_page_preview=true") \
  || { echo "tg.sh: curl failed - message NOT sent" >&2; exit 3; }

case "$resp" in
  *'"ok":true'*) : ;;
  *) echo "tg.sh: API refused: ${resp:0:200}" >&2; exit 4 ;;
esac
