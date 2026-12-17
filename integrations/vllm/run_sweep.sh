#!/usr/bin/env bash
# Exploratory timing only: does NOT imply exact AR token equivalence.
set -euo pipefail
ROOT="$PWD"
PYTHON="${PCTREE_PYTHON:-/workspace/slo-spark/.venv/bin/python}"
OUT="${PCTREE_RESULTS_DIR:-$ROOT/run/validation-v2}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/vllm:$ROOT/src"
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 VLLM_BATCH_INVARIANT="${PCTREE_BATCH_INVARIANT:-1}"
unset PCTREE_TRACE_FILE SLO_LOGIT_TRACE_FILE
"$PYTHON" - <<'PY'
import json
from pathlib import Path
p=Path('run/validation-v2')
grid=json.loads((p/'builder-grid.json').read_text())
assert len(grid)==12 and all(r['tokens_equal'] and r['parents_equal'] and r['valid_parent_order'] for r in grid)
audit=json.loads((p/'analysis.json').read_text())['audit_selection']
assert set(audit)=={'ar','chain','pctree'}
assert all(r['tokens_checked']>=500 and not r['non_maximal_selections'] for r in audit.values())
print('Mechanism checks passed; AR exact equivalence remains unresolved. Exploratory timing only.',flush=True)
PY
for label in ar chain pctree8 pctree16 pctree32; do
  arm="$label"; nodes=32
  case "$label" in pctree*) arm=pctree; nodes="${label#pctree}";; esac
  echo "SWEEP_START $label $(date -u +%FT%TZ)"
  timeout 1800 "$PYTHON" integrations/vllm/concurrency_sweep.py --execute \
    --arm "$arm" --nodes "$nodes" --checkout "$ROOT/vllm" \
    --output "$OUT/sweep-$label.json" > "$OUT/sweep-$label.log" 2>&1
  echo "SWEEP_DONE $label $(date -u +%FT%TZ)"
done
"$PYTHON" integrations/vllm/analyze_validation.py "$OUT" > "$OUT/analysis-stdout.log"
echo "SWEEP_SUITE_COMPLETE $(date -u +%FT%TZ)"
