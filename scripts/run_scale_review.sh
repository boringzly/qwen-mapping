#!/usr/bin/env bash
# Read artifacts only. Wait for completed validation and for the separate live report to catch up.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
scale=work/runs/scale-v1
test -s "$scale/ready.json" && test -d "$root" || exit 1
exec 9>"$root/scale-review.lock"
flock -n 9 || exit 0
guard(){
  for d in "$root" "$scale" "$root/change-recovery"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
}
run(){
  guard
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
      nice -n 12 python -u "$@"
}
wait_for(){
  echo "Waiting for $1"
  for name in expanded uniform adapt adapt_query; do
    while [[ ! -f "$scale/$name.$1.done" ]]; do
      guard
      if grep -qs '^failed-' "$scale/$name.state"; then exit 2; fi
      sleep 45
    done
  done
  run -c '
from pathlib import Path
import json, sys, time
root=Path("runs/scale-v1")
for _ in range(32):
    rows=json.loads((root/"summary.json").read_text())["rows"]
    if all(("satellite" in rows[n] if sys.argv[1]=="segment" else rows[n]["state"]=="complete")
           for n in ("expanded","uniform","adapt","adapt_query")):
        break
    if any((d/"stop").exists() for d in (root,Path("runs/maps-v1"))):
        sys.exit(75)
    time.sleep(15)
else:
    raise RuntimeError("The score report did not catch up")
' "$1"
}
if [[ ! -s "$root/scale-segment-full.json" ]]; then
  wait_for segment
  run -m scripts.scale_segment_audit --full
fi
if [[ ! -s "$root/scale-change-full.json" ]]; then
  wait_for legacy
  for name in uniform expanded adapt adapt_query; do
    if [[ ! -s "$root/change-recovery/$name.json" ]]; then
      echo "Checking $name"
      run -m scripts.change_recovery "$name"
    fi
  done
  run -m scripts.scale_change_audit full
fi
sha256sum "$root"/scale-{segment,change}-full.json
