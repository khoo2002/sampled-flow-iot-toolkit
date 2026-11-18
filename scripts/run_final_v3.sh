#!/usr/bin/env bash
# Round 4 / F1, third launcher (2026-10-06 17:25).  run_final.sh and run_final_v2.sh
# are still executing other lanes, so they are not edited in place.
#
# Why: seven:coverage-fit failed in 5 s (scripts/coverage_fit.py resolved
# configs/final/... against configs/final; fixed).  step() then wrote
# "LANE_FAILED seven" to the append-only log, and every wait_for() on a "seven:"
# step aborts on that marker (the old `reports` lane and the v2 `bernoulli` lane
# stopped; v2 `seven1` stops at its wait after windows-train1).  The log stays as
# it is (audit record).  Here wait_for() only fails when the dependency's OWN last
# event is STEP_FAIL, and step() never writes a lane-wide marker.
#   seven3    coverage-fit -> accumulate -> determinism -> baseline
#   seven1b   ablations -> rules-report        (after windows, windows-train1, windows-scaled)
#   bernoulli F3 Bernoulli sensitivity, 7-day (after seven:gru)
#   reports   train-rate-report                (after seven:windows-train1, long:long-train1, longabl:ablations-long)
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/final
LOG=results/final/run_log.txt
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
    exit 1
  fi
}

wait_for() {  # wait_for <lane:name>: until it is OK; give up if its last event is a failure
  local last
  until grep -q "^STEP_OK $1 " "$LOG" 2>/dev/null; do
    last=$(grep -E "^STEP_(START|FAIL) $1 " "$LOG" 2>/dev/null | tail -1)
    case "$last" in STEP_FAIL*) echo "dependency $1 failed"; exit 1 ;; esac
    sleep 60
  done
}

lane=${1:?lane}
echo "LANE_START $lane $(date -Is)" >> "$LOG"
case "$lane" in
  seven3)
    step seven:coverage-fit   PY scripts/coverage_fit.py --config $C/theory.yaml
    wait_for seven:windows          # Phase 0 accumulate reads window_metrics.json
    step seven:accumulate     PY scripts/run_accumulate.py --config $C/accumulate.yaml
    step seven:determinism    PY scripts/nfstream_determinism.py --config $C/determinism.yaml
    step seven:baseline       PY scripts/run_baseline.py --config $C/baseline.yaml
    ;;
  seven1b)
    wait_for seven:windows-train1
    wait_for seven:windows-scaled   # ablations reuse the main and scaled runs
    step seven:ablations      PY scripts/run_ablations.py --config $C/ablations.yaml
    step seven:rules-report   PY scripts/rules_report.py --config $C/rules_report.yaml
    ;;
  bernoulli)
    wait_for seven:gru               # start when lane seven2 has freed its cores
    B=configs/final_bernoulli
    step bernoulli:flows        PY scripts/export_flows.py --config $B/data.yaml --jobs 3
    step bernoulli:windows      PY scripts/run_windows.py --config $B/windows.yaml --max-minutes 600
    step bernoulli:coverage-fit PY scripts/coverage_fit.py --config $B/theory.yaml
    step bernoulli:accumulators PY scripts/run_accumulators.py --config $B/accumulators.yaml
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
