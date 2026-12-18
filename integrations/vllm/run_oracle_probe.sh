#!/usr/bin/env bash
set -euo pipefail
ROOT="$PWD"
OUT="$ROOT/run/oracle-budget-v1"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/vllm:$ROOT/src"
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 VLLM_BATCH_INVARIANT=1
unset PCTREE_TRACE_FILE SLO_LOGIT_TRACE_FILE
for label in chain pctree8 pctree16 pctree24 pctree32; do
 arm=chain;nodes=8
 case "$label" in pctree*) arm=pctree;nodes="${label#pctree}";; esac
 echo "ORACLE_START $label $(date -u +%FT%TZ)"
 timeout 600 /workspace/slo-spark/.venv/bin/python integrations/vllm/oracle_probe.py --arm "$arm" --nodes "$nodes" --source run/validation-v2/sweep-ar.json --checkout "$ROOT/vllm" --output "$OUT/$label.json" --execute > "$OUT/$label.log" 2>&1
 echo "ORACLE_DONE $label $(date -u +%FT%TZ)"
done
echo ORACLE_SUITE_COMPLETE
