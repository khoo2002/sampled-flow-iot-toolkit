#!/usr/bin/env bash
exec >> results/final/round5/run_long.log 2>&1
cd . || exit 1
echo "RUN_START $(date -Is)"
~/.venvs/iotdrift/bin/python scripts/run_round5_long.py --config configs/round5_long.yaml
echo "RUN_DONE exit=$? $(date -Is)"
