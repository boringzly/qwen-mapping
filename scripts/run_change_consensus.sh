#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-consensus
test -s "$out/plan.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if test -s "$out/verified.sha256";then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
if [[ ! -s "$out/audit.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
for action in score check;do
    test ! -e "$out/stop" && test ! -e work/runs/maps-v1/stop || exit 75
    bash "$script/flux_container.sh" env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        nice -n 17 python -u -m scripts.change_consensus "$action"
done
cd "$out"
sha256sum plan.json audit.json >verified.tmp
sha256sum -c verified.tmp
mv verified.tmp verified.sha256
