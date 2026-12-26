#!/usr/bin/env bash
# Single CPU controller. Reuse the original photo-first outputs and fixed cases.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/flux-guidance"
test -s "$out/smoke.json"
exec 8>"$out/run.lock"
flock -n 8 || exit 0
test ! -s "$out/verified.json" || exit 0
if [[ ! -s "$out/status.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
run(){
  for d in "$base" "$base/flux" "$base/flux-draft" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 PYTHONFAULTHANDLER=1 \
    nice -n 15 python -u -m scripts.flux_guidance_trial "$1"
}
run prepare
if [[ ! -s "$out/index.json" ]]; then run render; fi
if [[ ! -s "$out/audit.json" ]]; then run score; fi
run audit
