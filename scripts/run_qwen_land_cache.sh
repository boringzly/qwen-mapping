#!/usr/bin/env bash
# CPU-only Qwen feature extraction. Use an isolated lock and private training cache.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/qwen-land-cache
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/checked.json" || exit 0
encode_land(){
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 python -u -m scripts.qwen_land_cache "$1"
}
encode_land prepare
pids=()
for part in {0..3}; do
  test ! -s "$out/worker$part.json" || continue
  encode_land "$part" >>"logs/maps-qwen-land-$part.log" 2>&1 &
  pids+=("$!")
  sleep 3
done
failed=0
for pid in "${pids[@]}";do
  wait "$pid" || failed=1
done
test "$failed" = 0
encode_land publish
