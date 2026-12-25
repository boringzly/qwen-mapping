#!/usr/bin/env bash
# Run from the project root. No access to GPUs.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-encoding
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/checked.json" || exit 0
encode_pairs(){
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 8 python -u -m scripts.change_encoding "$1"
}
encode_pairs prepare
pids=()
for part in {0..2}; do
  test ! -s "$out/worker$part.json" || continue
  encode_pairs "$part" >>"logs/maps-cd-encode-$part.log" 2>&1 &
  pids+=("$!")
  sleep 3
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
test "$failed" = 0
encode_pairs publish
