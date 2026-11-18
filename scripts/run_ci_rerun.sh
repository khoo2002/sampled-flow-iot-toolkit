#!/usr/bin/env bash
# Re-run the steps that write Wilcoxon CSVs so they gain the ci_lo/ci_hi columns (paired bootstrap, devices as unit).
# Additive: the existing columns must not change (checked afterwards with git diff).  Lanes: unsw | diot.
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
L=results/final/ci_rerun_log.txt
exec >> "$L" 2>&1
step() { n=$1; shift; t0=$SECONDS; echo "START $n $(date -Is)"; if "$UV" run python "$@"; then echo "STEP_OK $n $((SECONDS-t0))s"; else echo "STEP_FAIL $n"; fi; }
case "${1:?unsw|diot}" in
  unsw)
    step unsw:sprt-low scripts/run_accumulators.py --config configs/round5_sprt_low.yaml
    step unsw:acc-long scripts/run_accumulators_long.py --config configs/final/accumulators_long.yaml
    step unsw:r5-7day scripts/run_round5_episodes.py --config configs/round5_episodes.yaml
    step unsw:r5-long scripts/run_round5_long.py --config configs/round5_long.yaml ;;
  diot)
    step diot:sprt-low scripts/run_accumulators.py --config configs/diot/sprt_low.yaml
    step diot:acc-long scripts/run_accumulators_long.py --config configs/diot/accumulators_long.yaml
    for r in 100 1000 10 1; do step diot:r5-7day-r$r scripts/run_round5_episodes.py --config configs/diot/round5_episodes_r$r.yaml --rates $r; done
    for r in 100 10 1; do step diot:r5-long-r$r scripts/run_round5_long.py --config configs/diot/round5_long_r$r.yaml --rates $r; done ;;
  unsw_rest)
    step unsw:acc-long scripts/run_accumulators_long.py --config configs/final/accumulators_long.yaml
    step unsw:r5-7day scripts/run_round5_episodes.py --config configs/round5_episodes.yaml
    step unsw:r5-long scripts/run_round5_long.py --config configs/round5_long.yaml ;;
  diot_rest)
    for r in 10 1; do step diot:r5-long-r$r scripts/run_round5_long.py --config configs/diot/round5_long_r$r.yaml --rates $r; done ;;
esac
echo "LANE_DONE $1 $(date -Is)"
