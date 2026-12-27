#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/temporal-selection
test -s "$out/plan.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if [[ -s "$out/verified.sha256" ]]; then
  (cd "$out" && sha256sum -c verified.sha256)
  exit 0
fi
[[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
for action in score check; do
  bash "$script/flux_container.sh" env MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 \
    nice -n 16 python -u -m scripts.temporal_selection "$action"
done
cd "$out"
sha256sum plan.json audit.json >verified.sha256.tmp
sha256sum -c verified.sha256.tmp
mv verified.sha256.tmp verified.sha256
