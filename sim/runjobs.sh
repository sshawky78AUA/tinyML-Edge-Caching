#!/bin/bash
# usage: runjobs.sh jobsfile ; runs each "octave-command|logname" line, 2 in parallel
cd "$(dirname "$0")"
run1() { cmd="${1%%|*}"; name="${1##*|}"; start=$(date +%s)
  octave -q --no-gui --eval "$cmd" > "logs/$name.log" 2>&1; st=$?
  echo "$name exit=$st $(( $(date +%s) - start ))s" >> logs/done.txt; }
export -f run1
xargs -a "$1" -d '\n' -P 2 -I{} bash -c 'run1 "$@"' _ {}
echo "ALLDONE $1" >> logs/done.txt
