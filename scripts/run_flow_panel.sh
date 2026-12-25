#!/usr/bin/env bash
# Run from the server project root. No GPU access or training-queue changes.
set -euo pipefail
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/flow-panel
mkdir -p "$out"
exec 9>"$out/panel.lock"
flock -n 9 || exit 0
test ! -s "$out/summary.json" || exit 0
test ! -e "$out/stop" && test ! -e "$out/../stop" || exit 1
run_panel(){
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u -m scripts.flow_panel "$1"
}
run_panel prepare
pids=()
for shard in {0..5}; do
  test ! -s "$out/worker$shard.json" || continue
  run_panel "$shard" >>"logs/maps-flow-panel-$shard.log" 2>&1 &
  pids+=("$!")
  sleep 2
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
test "$failed" = 0
run_panel publish
