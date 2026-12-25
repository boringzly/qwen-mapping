#!/usr/bin/env bash
# Separate CPU budget and lock from the existing two-date VAE cache.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-vision
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/checked.json" || exit 0
if [[ ! -s "$out/plan.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
run(){
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    nice -n 16 python -u -m scripts.change_vision "$1"
}
run prepare
pids=()
for part in 0 1 2; do
  test ! -s "$out/worker$part.json" || continue
  run "$part" >>"logs/maps-cd-vision-$part.log" 2>&1 &
  pids+=($!)
  sleep 3
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run publish
