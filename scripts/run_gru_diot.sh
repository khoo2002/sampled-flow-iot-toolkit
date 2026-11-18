#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
L=results/final/diot/gru_diot_log.txt
echo "START $(date -Is)" >> $L
"$HOME/.local/bin/uv" run python scripts/run_gru_accumulator.py --config configs/diot/gru_accumulator.yaml --rates 100 >> $L 2>&1
echo "END $(date -Is) rc=$?" >> $L
