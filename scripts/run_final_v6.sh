#!/usr/bin/env bash
# Round 4 / F1, sixth launcher (2026-10-06 21:20): lanes started after the WSL memory
# increase.  Earlier launchers stay as the record.
#
# Why: one long-horizon run needs ~6.6 GB and WSL had 15.8 GB (default = half of the
# 32 GB RAM); two long ablations started next to the main long run failed with
# "Cannot allocate memory".  Owner decision: raise WSL memory (.wslconfig 26 GB),
# restart WSL once the 7-day lanes and long:long are done, and run up to 3
# long-horizon processes at once.  Every step is skipped when already STEP_OK, so
# relaunching a lane only redoes what was not finished.
# Each step is tried up to 3 times (STEP_RETRY lines in the log).
# Robustness: concurrent appends to the log on /mnt/b can lose a line, so wait_for()
# treats a dependency as failed only for a STEP_FAIL written after this lane started.
#   long3      long -> long-train1 -> sweep -> sweep-report -> accumulators-long
#   ablnosrc   long ablation no src_port          ablLd2d  long ablation d2d dropped
#   scaledexp  long scaled-timeout flow export     ablscaled long ablation scaled timeouts (needs a slot)
#   ablrepL    long ablation report (run_ablations --target long, reuses all runs)
#   abl7       7-day ablation variants + report + rules report (skips what is done)
#   rest7      7-day baseline and Bernoulli steps if not yet done
#   reports    train-rate report
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/final
B=configs/final_bernoulli
LOG=results/final/run_log.txt
T0=$(date -Is)
PY() { "$UV" run python "$@"; }

step() {  # step <lane:name> <command...>
  local name=$1; shift
  if grep -q "^STEP_OK $name " "$LOG" 2>/dev/null; then echo "skip $name (done)"; return 0; fi
  # Up to 3 attempts: earlier failures were transient (a Windows PermissionError on
  # /mnt/b, out-of-memory); every script skips outputs that already exist.
  local attempt t0
  for attempt in 1 2 3; do
    echo "STEP_START $name $(date -Is) attempt=$attempt" >> "$LOG"
    t0=$SECONDS
    if "$@"; then
      echo "STEP_OK $name $(date -Is) $((SECONDS - t0))s" >> "$LOG"
      return 0
    fi
    echo "STEP_RETRY $name $(date -Is) $((SECONDS - t0))s attempt=$attempt failed" >> "$LOG"
    sleep 120
  done
  echo "STEP_FAIL $name $(date -Is) after 3 attempts" >> "$LOG"
  exit 1
}

wait_for() {  # wait_for <lane:name>: until OK; give up only on a FAIL written after this lane started
  until grep -q "^STEP_OK $1 " "$LOG" 2>/dev/null; do
    if awk -v n="$1" -v t0="$T0" '$1=="STEP_FAIL" && $2==n && $3 > t0 {f=1} END{exit !f}' "$LOG"; then
      echo "dependency $1 failed"; exit 1
    fi
    sleep 60
  done
}

wait_slot() {  # wait until fewer than 3 long-horizon python processes run (memory; RSS ~8 GB each)
  sleep $((RANDOM % 30))
  while [ "$(pgrep -fc 'bin/python scripts/run_(long_horizon|sweep|accumulators_long)\.py')" -ge 3 ]; do sleep 60; done
}

W="scripts/run_windows.py --config $C/windows.yaml --max-minutes 600"
L="scripts/run_long_horizon.py --config $C/long_horizon.yaml"
lane=${1:?lane}
echo "LANE_START $lane $T0" >> "$LOG"
case "$lane" in
  long3)
    step long:long               PY $L --timeout-mode fixed
    wait_slot; step long:long-train1        PY $L --train-rate 1
    wait_slot; step long:sweep              PY scripts/run_sweep.py --config $C/sweep.yaml
    step long:sweep-report       PY scripts/sweep_report.py --config $C/sweep_report.yaml
    wait_slot; step long:accumulators-long  PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml
    ;;
  ablnosrc) step longabl:abl-no-src-port PY $L --no-src-port --timeout-mode fixed --tag no-src-port ;;
  ablLd2d)  step longabl:abl-d2d-dropped PY $L --timeout-mode fixed --drop-device-to-device --tag d2d-dropped ;;
  scaledexp)
    step longabl:flows-long-scaled PY scripts/export_flows.py --config $C/data.yaml --long --timeout-mode scaled --rates 1,10,100,1000 --jobs 3 ;;
  ablscaled)
    wait_for longabl:flows-long-scaled
    wait_slot
    step longabl:abl-scaled PY $L --timeout-mode scaled --tag scaled-timeouts ;;
  ablrepL)
    wait_for long:long
    wait_for longabl:abl-no-src-port
    wait_for longabl:abl-d2d-dropped
    wait_for longabl:abl-scaled
    step longabl:ablations-long PY scripts/run_ablations.py --config $C/ablations.yaml --target long ;;
  abl7)
    step seven:abl-no-src-port PY $W --no-src-port --timeout-mode fixed --tag no-src-port
    step seven:abl-d2d-dropped PY $W --timeout-mode fixed --drop-device-to-device --tag d2d-dropped
    step seven:ablations       PY scripts/run_ablations.py --config $C/ablations.yaml
    step seven:rules-report    PY scripts/rules_report.py --config $C/rules_report.yaml ;;
  rest7)
    step seven:baseline        PY scripts/run_baseline.py --config $C/baseline.yaml
    step bernoulli:accumulators PY scripts/run_accumulators.py --config $B/accumulators.yaml ;;
  reports)
    wait_for seven:windows-train1
    wait_for long:long-train1
    wait_for longabl:ablations-long
    step reports:train-rate-report PY scripts/train_rate_report.py --config $C/train_rate_report.yaml ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
