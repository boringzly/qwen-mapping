#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/land-registration
test -s "$out/smoke.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
test ! -e "$out/verified.sha256" || exit 0
if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
for action in run check; do
  bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 \
    nice -n 12 python -u -m scripts.land_registration "$action"
done
cd "$out"
sha256sum plan.json inference.json scores.json predictions.json audit.json private-gallery.json >verified.sha256.tmp
mv verified.sha256.tmp verified.sha256
