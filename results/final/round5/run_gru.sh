#!/usr/bin/env bash
exec >> results/final/round5/run_gru.log 2>&1
cd . || exit 1
echo "RUN_START $(date -Is)"
~/.venvs/iotdrift/bin/python scripts/run_round5_gru.py --config configs/round5_gru.yaml
echo "RUN_DONE exit=$? $(date -Is)"
