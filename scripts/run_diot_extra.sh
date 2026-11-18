#!/usr/bin/env bash
# D-IoT: run steps that do not depend on the running baseline / long-horizon steps in parallel lanes
# (same step names and log as scripts/run_diot.sh, so its lanes skip them when they get there).
#   theory   seven:coverage-fit
#   acc      seven:accumulators -> seven:saidi -> seven:saidi-ports
#   acclong  long:accumulators-long
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/diot
R=results/final/diot
LOG=$R/run_log.txt
PY() { "$UV" run python "$@"; }
step() {
  local name=$1; shift
  if grep -q "^STEP_OK $name " "$LOG" 2>/dev/null; then echo "skip $name (done)"; return 0; fi
  echo "STEP_START $name $(date -Is)" >> "$LOG"
  local t0=$SECONDS
  if "$@"; then echo "STEP_OK $name $(date -Is) $((SECONDS - t0))s" >> "$LOG"
  else echo "STEP_FAIL $name $(date -Is) $((SECONDS - t0))s" >> "$LOG"; exit 1; fi
}
case "${1:?lane}" in
  theory)  step seven:coverage-fit PY scripts/coverage_fit.py --config $C/theory.yaml ;;
  acc)     step seven:accumulators PY scripts/run_accumulators.py --config $C/accumulators.yaml
           step seven:saidi        PY scripts/run_saidi.py --config $C/saidi.yaml
           step seven:saidi-ports  PY scripts/run_saidi_services.py --config $C/saidi.yaml --results $R --out $R/saidi_services ;;
  acclong) step long:accumulators-long PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml ;;
  *) echo "unknown lane"; exit 2 ;;
esac
echo "EXTRA_DONE $1 $(date -Is)" >> "$LOG"
