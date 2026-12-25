#!/usr/bin/env bash
# CPU-only independent trial. Reuse immutable training caches, never run the smoke test on validation.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/land-support-v2"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/audit.json" || exit 0
check_ready(){
  for d in "$root" "$out" "$root/qwen-land-cache" "$root/land-fusion" "$root/land-pyramid-v2"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 157286400 ]] || exit 75
  if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
phase(){
  check_ready
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 12 python -u -m scripts.land_support "$1"
}
phase prepare
if [[ ! -s "$out/epoch.pt" && ! -e "$out/smoke.sha256" ]]; then
  phase smoke
  sha256sum "$out/plan.json" >"$out/smoke.sha256"
fi
sha256sum -c "$out/smoke.sha256"
phase run
