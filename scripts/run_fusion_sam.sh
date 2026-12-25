#!/usr/bin/env bash
# SAM workers consume only the verified source class maps. Scoring runs in the original fusion image.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/fusion-sam"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/audit.json" || exit 0
check_ready(){
  for d in "$root" "$out" "$root/land-fusion"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 83886080 ]] || exit 75
}
run(){
  check_ready
  bash "$script/$1_container.sh" env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONFAULTHANDLER=1 \
    nice -n 12 python -u -m scripts.fusion_sam "$2"
}
check_ready
if [[ ! -s "$out/plan.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
run sam31 prepare
pids=()
for part in 0 1; do
  if [[ ! -s "$out/part$part.json" ]]; then
    run sam31 "$part" &
    pids+=($!)
  fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run flux score
