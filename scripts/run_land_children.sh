#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/land-children
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if [[ -s "$out/verified.sha256" ]];then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
for action in build check;do
    [[ "$action" != build || ! -s "$out/audit.json" ]] || continue
    bash "$script/flux_container.sh" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        nice -n 17 python -u -m scripts.land_children "$action"
done
cd "$out"
sha256sum plan.json private-index.json audit.json >verified.tmp
sha256sum -c verified.tmp
mv verified.tmp verified.sha256
