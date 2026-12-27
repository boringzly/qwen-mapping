#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/registered-reader
test -s "$out/smoke.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if test -s "$out/verified.sha256";then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
(cd work/runs/maps-v1/map-registration && sha256sum -c verified.sha256)
if [[ ! -s "$out/epoch.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
for action in run check;do
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        nice -n 17 python -u -m scripts.registered_reader "$action"
done
cd "$out"
sha256sum plan.json smoke.json inference.json scores.json predictions.json audit.json private-gallery.json >verified.tmp
sha256sum -c verified.tmp
mv verified.tmp verified.sha256
