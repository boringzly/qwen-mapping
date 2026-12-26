#!/usr/bin/env bash
# Resume validation shards only. A pre-existing worker can finish without interruption.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/cd-screen"
test -s "$out/inference.json"
exec 8>"$out/precision-run.lock"
flock -n 8 || exit 0
test ! -s "$out/scores.json" || exit 0
check(){
  for d in "$base" "$base/change" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
}
run(){
  check
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    nice -n 16 python -u -m scripts.change_screen_precision "$1"
}
worker(){
  local i=$1
  while [[ ! -s "$out/worker$i.json" ]]; do
    check
    if flock -n "$out/$i.lock" true; then
      run "$i"
      return
    fi
    sleep 30
  done
}
run prepare
pids=()
for i in 0 2 1; do
  if [[ ! -s "$out/worker$i.json" ]]; then
    worker "$i" >>"logs/maps-cd-precision-$i.log" 2>&1 &
    pids+=($!)
    sleep 2
  fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run publish
