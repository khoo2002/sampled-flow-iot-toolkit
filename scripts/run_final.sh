#!/usr/bin/env bash
# Round 4 / F1: final deterministic re-run (configs/final, results/final).
#
# Usage (inside WSL, from the repo root):  bash scripts/run_final.sh <lane>
# Lanes are independent single-threaded chains that can run side by side:
#   export7   7-day flow exports (fixed + scaled timeouts)
#   seven     everything on the 7-day data (needs export7)
#   long      long-horizon exports and runs (same-rate, train1, sweep, accumulators)
#   longabl   long-horizon scaled-timeout export + long ablations (needs long's exports)
#   reports   reports that need both 7-day and long results (needs seven + long + longabl)
# Every step is resumable: a step already logged as STEP_OK is skipped, and the
# underlying scripts skip outputs that already exist.  The log is
# results/final/run_log.txt (start/end time of every step, committed with the results).
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/final
LOG=results/final/run_log.txt
mkdir -p results/final
PY() { "$UV" run python "$@"; }

step() {  # step <lane:name> <command...>
  local name=$1; shift
  if grep -q "^STEP_OK $name " "$LOG" 2>/dev/null; then echo "skip $name (done)"; return 0; fi
  echo "STEP_START $name $(date -Is)" >> "$LOG"
  local t0=$SECONDS
  if "$@"; then
    echo "STEP_OK $name $(date -Is) $((SECONDS - t0))s" >> "$LOG"
  else
    echo "STEP_FAIL $name $(date -Is) $((SECONDS - t0))s" >> "$LOG"
    echo "LANE_FAILED ${name%%:*} $(date -Is)" >> "$LOG"
    exit 1
  fi
}

wait_for() {  # wait_for <lane:name>  (another lane's step)
  until grep -q "^STEP_OK $1 " "$LOG" 2>/dev/null; do
    grep -q "^LANE_FAILED ${1%%:*} " "$LOG" 2>/dev/null && { echo "dependency ${1} failed"; exit 1; }
    sleep 60
  done
}

lane=${1:?lane}
echo "LANE_START $lane $(date -Is)" >> "$LOG"
case "$lane" in
  export7)
    step export7:flows        PY scripts/export_flows.py --config $C/data.yaml --jobs 3
    step export7:flows-scaled PY scripts/export_flows.py --config $C/data.yaml --timeout-mode scaled --jobs 3
    ;;
  seven)
    wait_for export7:flows-scaled
    step seven:crosscheck     PY scripts/softflowd_crosscheck.py --config $C/data.yaml
    step seven:sanity         PY scripts/sampling_sanity.py --config $C/data.yaml
    step seven:baseline       PY scripts/run_baseline.py --config $C/baseline.yaml
    step seven:windows        PY scripts/run_windows.py --config $C/windows.yaml --window-rules export,start,span --max-minutes 600
    step seven:windows-scaled PY scripts/run_windows.py --config $C/windows.yaml --timeout-mode scaled --tag scaled-timeouts --window-rules export,start,span --max-minutes 600
    step seven:windows-train1 PY scripts/run_windows.py --config $C/windows.yaml --train-rate 1 --max-minutes 600
    step seven:ablations      PY scripts/run_ablations.py --config $C/ablations.yaml
    step seven:rules-report   PY scripts/rules_report.py --config $C/rules_report.yaml
    step seven:coverage-fit   PY scripts/coverage_fit.py --config $C/theory.yaml
    step seven:accumulate     PY scripts/run_accumulate.py --config $C/accumulate.yaml
    step seven:accumulators   PY scripts/run_accumulators.py --config $C/accumulators.yaml
    step seven:saidi          PY scripts/run_saidi.py --config $C/saidi.yaml
    step seven:gru            PY scripts/run_gru_accumulator.py --config $C/gru_accumulator.yaml
    step seven:determinism    PY scripts/nfstream_determinism.py --config $C/determinism.yaml
    ;;
  long)
    step long:flows-long-1       PY scripts/export_flows.py --config $C/data.yaml --long --rates 1 --jobs 4
    step long:flows-long-sampled PY scripts/export_flows.py --config $C/data.yaml --long --rates 10,100,1000 --jobs 4
    step long:sanity-long        PY scripts/sampling_sanity_long.py --config $C/data.yaml
    step long:long               PY scripts/run_long_horizon.py --config $C/long_horizon.yaml
    step long:long-train1        PY scripts/run_long_horizon.py --config $C/long_horizon.yaml --train-rate 1
    step long:sweep              PY scripts/run_sweep.py --config $C/sweep.yaml
    step long:sweep-report       PY scripts/sweep_report.py --config $C/sweep_report.yaml
    step long:accumulators-long  PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml
    ;;
  longabl)
    wait_for long:flows-long-sampled
    step longabl:flows-long-scaled PY scripts/export_flows.py --config $C/data.yaml --long --timeout-mode scaled --rates 1,10,100,1000 --jobs 3
    wait_for long:long
    step longabl:ablations-long    PY scripts/run_ablations.py --config $C/ablations.yaml --target long
    ;;
  reports)
    wait_for seven:windows-train1
    wait_for long:long-train1
    wait_for longabl:ablations-long
    step reports:train-rate-report PY scripts/train_rate_report.py --config $C/train_rate_report.yaml
    ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
