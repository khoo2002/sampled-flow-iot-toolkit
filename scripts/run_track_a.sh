#!/usr/bin/env bash
# Track A diagnostics runner (D-IoT first, then UNSW).  Log: results/final/track_a_log.txt
set -u
cd "$(dirname "$0")/.." || exit 1
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/iotdrift"
UV="$HOME/.local/bin/uv"
L=results/final/track_a_log.txt
case "${1:?smoke|diot|unsw}" in
  smoke) "$UV" run python scripts/diag_track_a.py --config configs/diot/accumulators_long.yaml --out results/final/diot/track_a_smoke --rates 100 --seeds 0 >> $L 2>&1 ;;
  diot)  echo "START diot $(date -Is)" >> $L; "$UV" run python scripts/diag_track_a.py --config configs/diot/accumulators_long.yaml --out results/final/diot/track_a >> $L 2>&1; echo "END diot $(date -Is) rc=$?" >> $L ;;
  unsw)  echo "START unsw $(date -Is)" >> $L; "$UV" run python scripts/diag_track_a.py --config configs/final/accumulators_long.yaml --out results/final/track_a_unsw >> $L 2>&1; echo "END unsw $(date -Is) rc=$?" >> $L ;;
esac
