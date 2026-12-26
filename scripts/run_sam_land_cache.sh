#!/usr/bin/env bash
# Three CPU workers, no GPU access and no validation cache.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/sam-land-cache"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/checked.json" || exit 0
if [[ ! -s "$out/plan.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
run(){
  test ! -e "$root/stop" && test ! -e "$out/stop" || exit 75
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 346030080 ]] || exit 75
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONFAULTHANDLER=1 \
      nice -n 15 python -u -m scripts.sam_land_cache "$1"
}
run prepare
pids=()
for i in 0 1 2; do
  if [[ ! -s "$out/worker$i.json" ]]; then
    run "$i" >>"logs/maps-sam-land-cache-$i.log" 2>&1 &
    pids+=("$!")
    sleep 4
  fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run publish
