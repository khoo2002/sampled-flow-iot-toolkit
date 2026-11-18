#!/usr/bin/env bash
# Round 4 / F1, second launcher (2026-10-06 17:15).  The first launcher
# (scripts/run_final.sh) was still executing the long / longabl / reports lanes, so
# it could not be edited in place; this file holds the re-planned 7-day lanes and
# the F3 Bernoulli lane.  Same step() / wait_for() / log as run_final.sh.
#
# Why: the 7-day `baseline` step ran > 3x its estimate single-threaded and was
# stopped (owner rule).  Owner decision: baseline LAST, still n_jobs=1.  The 7-day
# steps are spread over three single-threaded lanes that run side by side
# (process-level parallelism; every model still uses n_jobs=1).  Step names keep
# the "seven:" prefix so the `reports` lane of run_final.sh still finds them.
#   seven1    windows (3 rules) -> windows-train1 -> ablations -> rules-report
#   seven2    windows-scaled (3 rules) -> accumulators -> saidi -> gru
#   seven3    coverage-fit -> accumulate -> determinism -> baseline
#   bernoulli F3 Bernoulli sensitivity on the 7-day data (configs/final_bernoulli)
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
  seven1)
    step seven:windows        PY scripts/run_windows.py --config $C/windows.yaml --window-rules export,start,span --max-minutes 600
    step seven:windows-train1 PY scripts/run_windows.py --config $C/windows.yaml --train-rate 1 --max-minutes 600
    wait_for seven:windows-scaled   # ablations reuse the main and scaled runs
    step seven:ablations      PY scripts/run_ablations.py --config $C/ablations.yaml
    step seven:rules-report   PY scripts/rules_report.py --config $C/rules_report.yaml
    ;;
  seven2)
    step seven:windows-scaled PY scripts/run_windows.py --config $C/windows.yaml --timeout-mode scaled --tag scaled-timeouts --window-rules export,start,span --max-minutes 600
    step seven:accumulators   PY scripts/run_accumulators.py --config $C/accumulators.yaml
    step seven:saidi          PY scripts/run_saidi.py --config $C/saidi.yaml
    step seven:gru            PY scripts/run_gru_accumulator.py --config $C/gru_accumulator.yaml
    ;;
  seven3)
    step seven:coverage-fit   PY scripts/coverage_fit.py --config $C/theory.yaml
    wait_for seven:windows          # Phase 0 accumulate reads window_metrics.json
    step seven:accumulate     PY scripts/run_accumulate.py --config $C/accumulate.yaml
    step seven:determinism    PY scripts/nfstream_determinism.py --config $C/determinism.yaml
    step seven:baseline       PY scripts/run_baseline.py --config $C/baseline.yaml
    ;;
  bernoulli)
    wait_for seven:gru               # start when lane seven2 has freed its cores
    B=configs/final_bernoulli
    step bernoulli:flows        PY scripts/export_flows.py --config $B/data.yaml --jobs 3
    step bernoulli:windows      PY scripts/run_windows.py --config $B/windows.yaml --max-minutes 600
    step bernoulli:coverage-fit PY scripts/coverage_fit.py --config $B/theory.yaml
    step bernoulli:accumulators PY scripts/run_accumulators.py --config $B/accumulators.yaml
    ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
