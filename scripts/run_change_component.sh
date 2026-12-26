#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/cd-component"
test -s "$out/smoke.json"
exec 8>"$out/run.lock"
flock -n 8 || exit 0
test ! -s "$out/scores.json" || exit 0
run(){
  for dir in "$base" "$base/change" "$base/cd-screen" "$base/cd-calibration" "$base/cd-union" "$out"; do
    test ! -e "$dir/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    nice -n 17 python -u -m scripts.change_component "$1"
}
if [[ ! -s "$out/frozen.json" ]]; then
  if [[ ! -s "$out/sqrt.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
  run fit
fi
pids=()
for i in 0 1 2; do
  test ! -s "$out/worker$i.json" || continue
  run "val$i" >>"logs/maps-component-val$i.log" 2>&1 &
  pids+=($!)
  sleep 3
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run publish
