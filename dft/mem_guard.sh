#!/usr/bin/env bash
# Kill DFT ranks if their summed resident memory exceeds LIMIT_GB (default 50).
# Usage: dft/mem_guard.sh [LIMIT_GB] &   (run alongside a batch; stop it when the batch ends)
# Status: /tmp/mem_guard.last (current sum), /tmp/mem_guard.log (kills).
LIMIT_KB=$(( ${1:-50} * 1000 * 1000 ))
while true; do
  tot=0; pids=""
  for p in $(pgrep -f "single_point.py|run_field_response.py|relax_dft.py"); do
    r=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$r" ] && { tot=$((tot+r)); pids="$pids $p"; }
  done
  echo "$(date +%T) rss_sum_GB=$((tot/1000000))" > /tmp/mem_guard.last
  if [ "$tot" -gt "$LIMIT_KB" ]; then echo "$(date +%T) MEMORY LIMIT EXCEEDED ($((tot/1000000)) GB) - killing$pids" >> /tmp/mem_guard.log; kill $pids; fi
  sleep 5
done
