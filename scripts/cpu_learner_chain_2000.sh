#!/usr/bin/env bash
# CPU learner chain — 2000-chunk stride-sampled deepweb run.
# Uses the robust extractor (patched consolidate_memory.py) => clean entries from the start.
# Consolidate only; verify is available as a follow-up if wanted.
set -u
cd /root/yulan-loop
mkdir -p logs data-staging
PY=/root/.venvs/portallib/bin/python
echo "=== CPU consolidation start (2000-chunk) $(date -u +%FT%TZ) ==="
nice -n 19 "$PY" scripts/consolidate_memory.py \
  --in data-staging/corpus-deepweb-sample2000.jsonl \
  --out data-staging/memories-deepweb-cpu-2000.jsonl \
  --limit 2000 --max-chunk-tokens 2000 --max-new 384 \
  > logs/cpu-consolidate-2000.log 2>&1
echo "consolidate exit=$? $(date -u +%FT%TZ)"
echo "=== CPU 2000-chunk run DONE $(date -u +%FT%TZ) ==="