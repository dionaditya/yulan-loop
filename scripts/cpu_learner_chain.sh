#!/usr/bin/env bash
# cpu_learner_chain.sh — CPU scaled learner run (nice-19, service-first scheduling):
#   1) consolidate 200 stride-sampled deepweb chunks -> memory entries
#   2) verify those entries against source text (Learner-1 verifier pass)
set -u
cd /root/yulan-loop
mkdir -p logs data-staging
PY=/root/.venvs/portallib/bin/python

echo "=== CPU consolidation start $(date -u +%FT%TZ) ==="
nice -n 19 "$PY" scripts/consolidate_memory.py \
  --in data-staging/corpus-deepweb-sample200.jsonl \
  --out data-staging/memories-deepweb-cpu-200.jsonl \
  --limit 200 --max-chunk-tokens 2000 --max-new 384 \
  > logs/cpu-consolidate-200.log 2>&1
echo "consolidate exit=$? $(date -u +%FT%TZ)"

echo "=== CPU verification start $(date -u +%FT%TZ) ==="
nice -n 19 "$PY" scripts/verify_memories.py \
  --memories data-staging/memories-deepweb-cpu-200.jsonl \
  --chunks data-staging/corpus-deepweb-sample200.jsonl \
  --out data-staging/memories-deepweb-cpu-200-verified.jsonl \
  --limit 200 --max-text-chars 4000 --max-new 160 \
  > logs/cpu-verify-200.log 2>&1
echo "verify exit=$? $(date -u +%FT%TZ)"
echo "=== CPU learner chain DONE $(date -u +%FT%TZ) ==="