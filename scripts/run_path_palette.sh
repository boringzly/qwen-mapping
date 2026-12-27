#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/path-palette
test -s "$out/smoke.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if [[ -s "$out/verified.sha256" ]];then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
if [[ ! -s "$out/status.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
for source in land-paths map-registration;do
    (cd "work/runs/maps-v1/$source" && sha256sum -c verified.sha256)
done
for action in train evaluate score check;do
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        nice -n 17 python -u -m scripts.path_palette "$action"
done
cd "$out"
sha256sum plan.json smoke.json inference.json predictions.json scores.json rgb-index.json audit.json private-gallery.json >verified.tmp
sha256sum --check verified.tmp
mv verified.tmp verified.sha256
