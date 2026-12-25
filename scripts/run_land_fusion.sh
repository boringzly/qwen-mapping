#!/usr/bin/env bash
# Run after starting the feature cache. No GPU access and no new training after weekend cutoff.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/land-fusion"
cache="$root/qwen-land-cache"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/scores.json" || exit 0
run_phase(){
  local args=(scripts.land_fusion "$1")
  if [[ "$1" == run ]]; then args=(scripts.cpu_adam land); fi
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 python -u -m "${args[@]}"
}
check_ready(){
  test ! -e "$root/stop" && test ! -e "$cache/stop" && test ! -e "$out/stop" || exit 75
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 157286400 ]] || exit 75
  if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
check_ready
run_phase prepare
echo "Waiting for Qwen image features"
while [[ ! -s "$cache/checked.json" ]]; do
  check_ready
  sleep 60
done
check_ready
run_phase run
