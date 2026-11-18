#!/usr/bin/env bash
# Round 4 / F3, fifth launcher (2026-10-06 20:55): the Bernoulli lane after the
# coverage_fit fix (its Round 2 reproduction assert now applies to systematic flows
# only; Bernoulli flows differ by design).  Same step()/wait_for()/log as v4.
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
  bernoulli2)
    B=configs/final_bernoulli
    step bernoulli:coverage-fit PY scripts/coverage_fit.py --config $B/theory.yaml
    step bernoulli:accumulators PY scripts/run_accumulators.py --config $B/accumulators.yaml
    ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
