#!/usr/bin/env bash
# A single independent owner. Never allocate a GPU, produce caches, or modify the two GPU queues.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/cd-fusion"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/scores.json" || exit 0
check_ready(){
  for d in "$base" "$base/cd-encoding" "$base/cd-vision" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 157286400 ]] || exit 75
}
check_window(){
  if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
run(){
  check_ready
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    nice -n 14 python -u -m "scripts.temporal_$1" "$2"
}
check_window
run train prepare
run eval prepare
echo "Waiting for both verified training indexes"
while [[ ! -s "$base/cd-vision/checked.json" || ! -s "$base/cd-encoding/checked.json" ]]; do
  check_window
  check_ready
  sleep 90
done
if [[ ! -s "$out/inference.json" ]]; then
  check_window
  run train train
fi
run train verify
pids=()
for part in {0..5}; do
  test ! -s "$out/worker$part.json" || continue
  run eval "$part" >>"logs/maps-cd-fusion-val-$part.log" 2>&1 &
  pids+=($!)
  sleep 4
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run eval publish
