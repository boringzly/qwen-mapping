#!/usr/bin/env bash
# Test the live decoder on training inputs first. Wait for all three sealed training shards.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
cache="$root/sam-land-cache"
out="$root/land-sam-features-v4"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/audit.json" || exit 0
check_ready(){
  for d in "$root" "$cache" "$out" "$root/land-support-v2" "$root/land-pyramid-v2" "$root/land-fusion" "$root/qwen-land-cache"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 346030080 ]] || exit 75
  if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
run(){
  check_ready
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 \
    nice -n 12 python -u -m scripts.land_sam_features "$1"
}
run prepare
if [[ ! -s "$out/smoke.json" ]]; then
  for i in 0 1 2; do
    while [[ ! -s "$cache/checked.json" ]] && ! grep -qE '"n": ([6-9]|[1-9][0-9]+),' "$cache/progress$i.json" 2>/dev/null; do
      check_ready
      sleep 30
    done
  done
  run smoke
fi
echo "Waiting for checked SAM training grids"
while [[ ! -s "$cache/checked.json" ]]; do
  check_ready
  sleep 60
done
run run
