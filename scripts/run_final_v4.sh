#!/usr/bin/env bash
# Round 4 / F1, fourth launcher (2026-10-06 20:20).  Earlier launchers stay as the record.
#
# Why:
# - long:flows-long-sampled failed: 1 of 174 jobs (2017-01-24, 1:10) hit a transient
#   Windows PermissionError on /mnt/b; the export is resumable, so the step is re-run
#   (it only exports the missing day).  The v1 long/longabl lanes stopped on it.
# - seven:ablations failed: run_ablations.py starts run_windows.py without
#   --max-minutes, and the default 60-min guard stopped the single-threaded run
#   (projected 200 min).  The variants are now run directly with the same arguments
#   (printed by run_ablations.py --dry-run) plus --max-minutes 600, each in its own
#   single-threaded lane; run_ablations.py then reuses all outputs and writes the report.
#   (The v2 seven1 lane also started ablations, because its wait had already passed;
#   both copies failed at the guard and wrote nothing.)
# - The long-horizon ablation variants run in parallel lanes for the same reason.
# Step names match the earlier launchers so their waiting lanes (v3 reports) still work.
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

W="scripts/run_windows.py --config $C/windows.yaml --max-minutes 600"
L="scripts/run_long_horizon.py --config $C/long_horizon.yaml"
lane=${1:?lane}
echo "LANE_START $lane $(date -Is)" >> "$LOG"
case "$lane" in
  abl7a) step seven:abl-no-src-port PY $W --no-src-port --timeout-mode fixed --tag no-src-port ;;
  abl7b) step seven:abl-d2d-dropped PY $W --timeout-mode fixed --drop-device-to-device --tag d2d-dropped ;;
  abl7rep)
    wait_for seven:abl-no-src-port
    wait_for seven:abl-d2d-dropped
    step seven:ablations      PY scripts/run_ablations.py --config $C/ablations.yaml
    step seven:rules-report   PY scripts/rules_report.py --config $C/rules_report.yaml
    ;;
  long2)
    step long:flows-long-sampled PY scripts/export_flows.py --config $C/data.yaml --long --rates 10,100,1000 --jobs 4
    step long:sanity-long        PY scripts/sampling_sanity_long.py --config $C/data.yaml
    step long:long               PY $L --timeout-mode fixed
    step long:long-train1        PY $L --train-rate 1
    step long:sweep              PY scripts/run_sweep.py --config $C/sweep.yaml
    step long:sweep-report       PY scripts/sweep_report.py --config $C/sweep_report.yaml
    step long:accumulators-long  PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml
    ;;
  ablLa)
    wait_for long:flows-long-sampled
    step longabl:abl-no-src-port PY $L --no-src-port --timeout-mode fixed --tag no-src-port ;;
  ablLb)
    wait_for long:flows-long-sampled
    step longabl:abl-d2d-dropped PY $L --timeout-mode fixed --drop-device-to-device --tag d2d-dropped ;;
  ablLc)
    wait_for long:flows-long-sampled
    step longabl:flows-long-scaled PY scripts/export_flows.py --config $C/data.yaml --long --timeout-mode scaled --rates 1,10,100,1000 --jobs 3
    step longabl:abl-scaled      PY $L --timeout-mode scaled --tag scaled-timeouts ;;
  ablLrep)
    wait_for long:long
    wait_for longabl:abl-no-src-port
    wait_for longabl:abl-d2d-dropped
    wait_for longabl:abl-scaled
    step longabl:ablations-long  PY scripts/run_ablations.py --config $C/ablations.yaml --target long
    ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
