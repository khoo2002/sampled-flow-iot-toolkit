#!/usr/bin/env bash
# Round 5 activity log (owner request: proof that the CPU works on the experiments,
# readable offline).  Every 5 min it appends to results/final/round5/activity_log.txt:
# time, WORKING / IDLE, CPU busy % of the whole VM over the interval, load, memory,
# and one line per experiment process (script, live %CPU, RSS, elapsed time).
# It also keeps WSL awake while it runs.  It stops when the file
# results/final/round5/STOP_ACTIVITY exists, or after 24 h.
# Start (from Windows, hidden):  wsl.exe -d Ubuntu-22.04 -- bash <repo>/scripts/round5_activity.sh
IOT=.
D=${1:-$IOT/results/final/round5}
OUT=$D/activity_log.txt
STOP=$D/STOP_ACTIVITY
END=$(( $(date +%s) + 24 * 3600 ))
mkdir -p "$(dirname "$OUT")"
read -r _ u n s i w x y z _ < /proc/stat; prev_busy=$((u+n+s+x+y+z)); prev_all=$((prev_busy+i+w))
echo "ACTIVITY_START $(date -Is)" >> "$OUT"
while [ ! -e "$STOP" ] && [ "$(date +%s)" -lt "$END" ]; do
  sleep 300
  read -r _ u n s i w x y z _ < /proc/stat; busy=$((u+n+s+x+y+z)); all=$((busy+i+w))
  pct=$(( 100 * (busy - prev_busy) / (all - prev_all + 1) )); prev_busy=$busy; prev_all=$all
  mem=$(free -m | awk '/Mem:/{print $3"/"$2" MB"}')
  procs=$(top -b -c -n 2 -d 3 -w 512 | awk '/^top -/{blk++} blk==2 && /bin\/python /{print}')
  n=$(printf "%s" "$procs" | grep -c python)
  state="WORKING"; [ "$n" -eq 0 ] && state="IDLE"
  echo "$(date -Is) $state cpu_busy=${pct}% load=$(cut -d' ' -f1 /proc/loadavg) mem=$mem experiment_procs=$n" >> "$OUT"
  ps -eo pid,rss,etime,args --no-headers | grep 'bin/python ' | grep -v grep | while read -r pid rss et prog rest; do
    live=$(printf "%s\n" "$procs" | awk -v p="$pid" '$1==p{print $9}')
    echo "    pid=$pid live_cpu=${live:-?}% rss=$((rss/1024))MB elapsed=$et $(echo "$rest" | cut -c1-120)" >> "$OUT"
  done
done
echo "ACTIVITY_STOP $(date -Is)" >> "$OUT"
