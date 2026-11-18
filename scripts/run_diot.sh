#!/usr/bin/env bash
# D-IoT (second dataset) run: the UNSW final pipeline on configs/diot, results under results/final/diot.
#
# Usage (inside WSL, from the repo root):  bash scripts/run_diot.sh <lane>
#   flows    flow export for every D-IoT day (7-day window + long horizon share one flow tree)
#   seven    7-day setup: windows (C1/C2), 7-day sweep + decomposition (C1), coverage theory (C3),
#            accumulators + SPRT (C4), Saidi-style main arm + port-only arm (C4)   [needs flows]
#   long     long horizon: same-rate and train-on-1:1, accumulators / SPRT (C5)   [needs flows]
#   reports  train-rate report (C2)                                                [needs seven + long]
# Same step/resume/log mechanics as scripts/run_final.sh; log results/final/diot/run_log.txt.
# Not run on D-IoT (UNSW-only appendix material): scaled-timeout and d2d ablations, the
# softflowd cross-check, the GRU accumulator, the start/span window rules.
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/diot
R=results/final/diot
LOG=$R/run_log.txt
mkdir -p "$R"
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
  flows)
    step flows:design        PY scripts/diot_design.py
    step flows:flows-1       PY scripts/export_flows.py --config $C/data.yaml --long --rates 1 --jobs 4
    step flows:flows-sampled PY scripts/export_flows.py --config $C/data.yaml --long --rates 10,100,1000 --jobs 4
    step flows:sanity        PY scripts/sampling_sanity.py --config $C/data.yaml
    ;;
  seven)
    wait_for flows:flows-sampled
    step seven:baseline       PY scripts/run_baseline.py --config $C/baseline.yaml
    step seven:windows        PY scripts/run_windows.py --config $C/windows.yaml --window-rules export --max-minutes 600
    step seven:windows-train1 PY scripts/run_windows.py --config $C/windows.yaml --train-rate 1 --window-rules export --max-minutes 600
    step seven:sweep7         PY scripts/run_sweep_7day.py --config $C/sweep7.yaml
    step seven:sweep7-report  PY scripts/sweep_report.py --config $C/sweep7_report.yaml
    step seven:coverage-fit   PY scripts/coverage_fit.py --config $C/theory.yaml
    step seven:accumulators   PY scripts/run_accumulators.py --config $C/accumulators.yaml
    step seven:saidi          PY scripts/run_saidi.py --config $C/saidi.yaml
    step seven:saidi-ports    PY scripts/run_saidi_services.py --config $C/saidi.yaml --results $R --out $R/saidi_services
    ;;
  long)
    wait_for flows:flows-sampled
    step long:long              PY scripts/run_long_horizon.py --config $C/long_horizon.yaml
    step long:long-train1       PY scripts/run_long_horizon.py --config $C/long_horizon.yaml --train-rate 1
    step long:accumulators-long PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml
    ;;
  reports)
    wait_for seven:windows-train1
    wait_for long:long-train1
    step reports:train-rate-report PY scripts/train_rate_report.py --config $C/train_rate_report.yaml
    ;;
  round5)
    # Round-5 episode baselines on D-IoT (owner cap: 4 h in total across restarts, one run per rate,
    # headline rate first).  Outputs: results/final/diot/round5_episodes/r<rate>/ (merged by paper_diot.py).
    R5=$R/round5_episodes; mkdir -p "$R5"
    [ -f "$R5/START_EPOCH" ] || date +%s > "$R5/START_EPOCH"
    CAP=14400
    for rate in 100 1000 10 1; do
      left=$(( CAP - ( $(date +%s) - $(cat "$R5/START_EPOCH") ) ))
      if grep -q "^STEP_OK round5:r$rate " "$LOG"; then continue; fi
      if [ "$left" -le 300 ]; then echo "CAP_HIT round5 before rate $rate $(date -Is)" >> "$LOG"; continue; fi
      sed -e "s#^accumulators_config:.*#accumulators_config: configs/diot/accumulators.yaml#" \
          -e "s#^output_dir:.*#output_dir: $R5/r$rate#" \
          -e "s#^dump_dir:.*#dump_dir: data/interim/diot/round5#" \
          -e "s#^saidi_adaptive_csv:.*#saidi_adaptive_csv: results/final/diot/saidi/adaptive.csv#" \
          configs/round5_episodes.yaml > "configs/diot/round5_episodes_r$rate.yaml"
      step round5:r$rate timeout "$left" "$UV" run python scripts/run_round5_episodes.py --config "configs/diot/round5_episodes_r$rate.yaml" --rates $rate
    done
    ;;
  round5long)
    # Same for the long-horizon episodes (Fig 6b); shares the 4 h clock of the round5 lane.
    R5=$R/round5_episodes; mkdir -p "$R5"
    [ -f "$R5/START_EPOCH" ] || date +%s > "$R5/START_EPOCH"
    CAP=14400
    for rate in 100 10 1; do  # Task L-b has no 1:1000
      left=$(( CAP - ( $(date +%s) - $(cat "$R5/START_EPOCH") ) ))
      if grep -q "^STEP_OK round5long:r$rate " "$LOG"; then continue; fi
      if [ "$left" -le 300 ]; then echo "CAP_HIT round5long before rate $rate $(date -Is)" >> "$LOG"; continue; fi
      sed -e "s#^accumulators_long_config:.*#accumulators_long_config: configs/diot/accumulators_long.yaml#" \
          -e "s#^output_dir:.*#output_dir: $R5/long_r$rate#" \
          -e "s#^dump_dir:.*#dump_dir: data/interim/diot/round5#" \
          configs/round5_long.yaml > "configs/diot/round5_long_r$rate.yaml"
      step round5long:r$rate timeout "$left" "$UV" run python scripts/run_round5_long.py --config "configs/diot/round5_long_r$rate.yaml" --rates $rate
    done
    ;;
  tracka)
    # placeholder so the watchdog can supervise scripts/run_track_a_all.sh (which writes LANE_DONE tracka itself)
    until grep -q "^LANE_DONE tracka " "$LOG"; do sleep 30; done
    exit 0
    ;;
  *) echo "unknown lane $lane"; exit 2 ;;
esac
echo "LANE_DONE $lane $(date -Is)" >> "$LOG"
