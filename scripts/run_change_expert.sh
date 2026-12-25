#!/usr/bin/env bash
# One CPU-only paired trial. The training encoder cache is owned by run_change_encoding.sh.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/cd-expert"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/scores.json" || exit 0
run_pair(){
  local args=(scripts.change_expert "$1")
  if [[ "$1" == train ]]; then args=(scripts.cpu_adam change); fi
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 8 python -u -m "${args[@]}"
}
check_ready(){
  test ! -e "$root/stop" && test ! -e "$root/cd-encoding/stop" && test ! -e "$out/stop" || exit 75
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 125829120 ]] || exit 75
}
check_ready
run_pair prepare
echo "Waiting for checked training features"
while [[ ! -s "$root/cd-encoding/checked.json" ]]; do
  check_ready
  sleep 60
done
check_ready
if [[ ! -s "$out/inference.json" ]]; then
  [[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
  run_pair train
fi
pids=()
for part in {0..3}; do
  test ! -s "$out/worker$part.json" || continue
  check_ready
  run_pair "$part" >>"logs/maps-cd-expert-val-$part.log" 2>&1 &
  pids+=("$!")
  sleep 3
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
test "$failed" = 0
run_pair publish
