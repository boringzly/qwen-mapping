#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/latent-projection"
test -s "$out/plan.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
test ! -e "$out/verified.sha256" || exit 0
while [[ ! -f "$base/land-latent/verified.sha256" ]]; do
    for d in "$out" "$base" "$base/land-latent";do test ! -e "$d/stop" || exit 75;done
    if [[ $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
    sleep 45
done
(cd "$base/land-latent";sha256sum -c verified.sha256)
for action in run check;do
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        nice -n 16 python -u -m scripts.latent_projection "$action"
done
cd "$out"
sha256sum plan.json index.json scores.json audit.json private-gallery.json private-raw.json >verified.sha256.tmp
mv verified.sha256.tmp verified.sha256
