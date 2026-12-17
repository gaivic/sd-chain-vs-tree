#!/usr/bin/env bash
# Run manually after the existing experiment has finished. Does not change Pod stopAt.
set -euo pipefail
cd /workspace/pctree-20261217
export PYTHONPATH="$PWD/vllm:$PWD/src"
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
unset PCTREE_TRACE_FILE VLLM_BATCH_INVARIANT
PY=/workspace/slo-spark/.venv/bin/python
OUT="$PWD/run/bench-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$OUT"
echo "Results: $OUT"
# Refuse to overlap another compute process on this dedicated GPU.
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$BUSY" ]]; then
  echo "GPU already has compute processes. Finish them before benchmarking: $BUSY"
  exit 1
fi
for b in 1 8; do
  for arm in ar chain pctree; do
    # Preserve the existing hard stop; don't begin a 15-minute job too close to it.
    python3 - <<'PY'
from datetime import datetime, timezone
stop=datetime.fromisoformat('2026-12-17T21:27:54+00:00')
remaining=(stop-datetime.now(timezone.utc)).total_seconds()
if remaining < 900:
    raise SystemExit('Less than 15 minutes before the original hard stop; no new run started. Existing results are saved.')
PY
    echo "START $arm batch=$b $(date -u +%FT%TZ)"
    timeout 900 "$PY" integrations/vllm/benchmark.py \
      --arm "$arm" --batch-size "$b" --nodes 32 \
      --max-tokens 256 --repeats 3 --fixed-length \
      --checkout "$PWD/vllm" --output "$OUT/$arm-b$b.json" --execute \
      > "$OUT/$arm-b$b.log" 2>&1
    echo "DONE $arm batch=$b"
    python3 integrations/vllm/summarize_benchmark.py "$OUT"
  done
done
