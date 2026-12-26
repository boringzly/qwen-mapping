#!/usr/bin/env bash
# One independent CPU study. Original predictions, GPU queues and training exports are read-only.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/cd-screen"
test -s "$base/specialist-audit.json" && test -s "$base/scale-change-full.json"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/scores.json" || exit 0
run(){
  for d in "$base" "$base/change" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
  if [[ ! -s "$out/inference.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    nice -n 16 python -u -m scripts.change_screen "$1"
}
run prepare
if [[ ! -s "$out/smoke.json" ]]; then run smoke; fi
if [[ ! -s "$out/inference.json" ]]; then run train; fi
pids=()
for i in 0 1 2; do
  if [[ ! -s "$out/worker$i.json" ]]; then
    run "$i" >>"logs/maps-cd-screen-$i.log" 2>&1 &
    pids+=($!)
    sleep 3
  fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run publish
