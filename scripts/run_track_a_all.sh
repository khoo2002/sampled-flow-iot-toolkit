#!/usr/bin/env bash
bash "$(dirname "$0")/run_track_a.sh" diot
bash "$(dirname "$0")/run_track_a.sh" unsw
echo "LANE_DONE tracka $(date -Is)" >> "$(dirname "$0")/../results/final/diot/run_log.txt"
