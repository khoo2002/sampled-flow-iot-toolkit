#!/usr/bin/env bash
# D-IoT rerun after copy removal (decision 12 Oct 2026).  Old outputs: results/final/diot_pre_dedup, data/interim/diot_pre_dedup,
# data/raw/diot/days_pre_dedup.  Usage (WSL, repo root):  bash scripts/run_diot_rerun.sh <lane>
#   extract   six extraction lanes in parallel (dedup_ms from configs/diot/extract.yaml)
#   main      extract -> flows -> (seven | long in parallel) -> reports -> extra steps (resumable: steps skip when done)
# Log: results/final/diot/rerun_log.txt (and run_log.txt written by run_diot.sh).
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
C=configs/diot
R=results/final/diot
LOG=$R/rerun_log.txt
mkdir -p "$R"
exec >> "$LOG" 2>&1
PY() { "$UV" run python "$@"; }
say() { echo "$(date -Is) $*"; }

step() {  # step <name> <command...>   (own log lines, skip when done)
  local name=$1; shift
  if grep -q "^STEP_OK $name " "$R/run_log.txt" 2>/dev/null; then say "skip $name"; return 0; fi
  echo "STEP_START $name $(date -Is)" >> "$R/run_log.txt"
  local t0=$SECONDS
  if "$@"; then echo "STEP_OK $name $(date -Is) $((SECONDS - t0))s" >> "$R/run_log.txt"
  else echo "STEP_FAIL $name $(date -Is) $((SECONDS - t0))s" >> "$R/run_log.txt"; say "FAILED $name"; return 1; fi
}

extract_lane() {  # extract_lane <part> <FIRST:LAST>
  local part=$1 days=$2 f=data/raw/diot/extract_$1.log
  if grep -q "LANE_DONE exit=0" "$f" 2>/dev/null; then return 0; fi
  { echo "LANE_START $(date -Is)"; PY scripts/extract_diot.py --part "$part" --days "$days"; echo "LANE_DONE exit=$? $(date -Is)"; } >> "$f" 2>&1
}

case "${1:?lane}" in
  main)
    say "RERUN_START"
    if ! grep -q "^STEP_OK extract:all " "$R/run_log.txt" 2>/dev/null; then
      extract_lane a 2023-07-19:2023-08-01 &
      extract_lane b 2023-08-09:2023-08-20 &
      extract_lane c 2023-09-01:2023-09-05 &
      extract_lane d 2024-03-27:2024-04-01 &
      extract_lane e 2024-04-16:2024-04-21 &
      extract_lane f 2024-05-22:2024-05-27 &
      wait
      for p in a b c d e f; do
        grep -q "LANE_DONE exit=0" data/raw/diot/extract_$p.log || { say "extract lane $p failed"; exit 1; }
      done
      echo "STEP_OK extract:all $(date -Is) 0s" >> "$R/run_log.txt"
    fi
    bash scripts/run_diot.sh flows || exit 1
    bash scripts/run_diot.sh seven & P1=$!
    bash scripts/run_diot.sh long & P2=$!
    wait $P1; wait $P2
    bash scripts/run_diot.sh reports
    # extras: low-threshold SPRT, episodes, Track A, GRU at 1:100
    step extra:sprt-low PY scripts/run_accumulators.py --config $C/sprt_low.yaml
    bash scripts/run_diot.sh round5
    bash scripts/run_diot.sh round5long
    step extra:track-a PY scripts/diag_track_a.py --config $C/accumulators_long.yaml --out $R/track_a
    step extra:gru PY scripts/run_gru_accumulator.py --config $C/gru_accumulator.yaml --rates 100
    say "RERUN_DONE"
    echo "LANE_DONE rerun $(date -Is)" >> "$R/run_log.txt"
    ;;
  rest)
    # steps that do not need long:long-train1; run beside it (the main lane skips them when it gets there)
    step long:accumulators-long PY scripts/run_accumulators_long.py --config $C/accumulators_long.yaml
    step extra:sprt-low PY scripts/run_accumulators.py --config $C/sprt_low.yaml
    bash scripts/run_diot.sh round5
    bash scripts/run_diot.sh round5long
    step extra:track-a PY scripts/diag_track_a.py --config $C/accumulators_long.yaml --out $R/track_a
    step extra:gru PY scripts/run_gru_accumulator.py --config $C/gru_accumulator.yaml --rates 100
    say "REST_DONE"
    ;;
  *) echo "unknown lane"; exit 2 ;;
esac
