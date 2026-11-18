#!/usr/bin/env bash
# Bernoulli twin of the extended-grid SPRT run (paper table C.14 T_0.9 rows).
cd "$(dirname "$0")/.." || exit 1
exec >> results/final/bernoulli/sprt_low/run_log.txt 2>&1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
echo "START $(date -Is)"
"$HOME/.local/bin/uv" run python scripts/run_accumulators.py --config configs/final_bernoulli/sprt_low.yaml && echo RUN_DONE || echo RUN_FAIL
