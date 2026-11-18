#!/usr/bin/env bash
exec >> results/final/round5/run_sweep7.log 2>&1
cd . || exit 1
echo "RUN_START $(date -Is)"
~/.venvs/iotdrift/bin/python scripts/run_sweep_7day.py --config configs/round5_sweep7.yaml
rc=$?
echo "SWEEP_DONE exit=$rc $(date -Is)"
if [ "$rc" -eq 0 ]; then
  ~/.venvs/iotdrift/bin/python scripts/sweep_report.py --config configs/round5_sweep7_report.yaml
  rc=$?
fi
echo "RUN_DONE exit=$rc $(date -Is)"
