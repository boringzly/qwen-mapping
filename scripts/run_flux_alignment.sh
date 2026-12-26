#!/usr/bin/env bash
# Independent post-processing of the existing generated maps. No GPU or regeneration.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/flux-alignment"
test -s "$base/flux-draft/plan.json"
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8 || exit 0
test ! -s "$out/verified.json" || exit 0
check(){
  for d in "$base" "$base/flux" "$base/flux-draft" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
  if [[ ! -s "$out/status.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
run(){
  check
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONFAULTHANDLER=1 \
    nice -n 15 python -u -m "scripts.$1" "$2"
}
run flux_alignment prepare
echo "Waiting for complete generation and parent audit"
while ! test -s "$base/flux-draft/audit.json"; do
  check
  sleep 60
done
run flux_draft audit
if [[ ! -s "$out/audit.json" ]]; then run flux_alignment run; fi
run flux_alignment audit
