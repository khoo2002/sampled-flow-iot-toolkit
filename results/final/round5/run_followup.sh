#!/usr/bin/env bash
# Round 5 follow-up lanes (owner items 2 and 3). Each lane logs to its own file; RUN_DONE when all finish.
D=.
L=$D/results/final/round5
cd "$D" || exit 1
PY=~/.venvs/iotdrift/bin/python
lane() { name=$1; shift; { echo "LANE_START $(date -Is)"; "$@"; echo "LANE_DONE exit=$? $(date -Is)"; } >> "$L/lane_$name.log" 2>&1; }
echo "RUN_START $(date -Is)" >> "$L/run_followup.log"
lane sprt_low $PY scripts/run_accumulators.py --config configs/round5_sprt_low.yaml &
lane guardoff_acc $PY scripts/run_accumulators.py --config configs/round5_guardoff/accumulators.yaml --rates 1 10 &
lane guardoff_sweep7 bash -c "$PY scripts/run_sweep_7day.py --config configs/round5_guardoff/sweep7.yaml && $PY scripts/sweep_report.py --config configs/round5_guardoff/sweep7_report.yaml" &
lane guardoff_saidi $PY scripts/run_saidi.py --config configs/round5_guardoff/saidi.yaml &
lane sweep7_check $PY scripts/run_sweep_7day.py --config configs/round5_sweep7.yaml --check-only &
wait
echo "RUN_DONE $(date -Is)" >> "$L/run_followup.log"
