#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-islands
test -s "$out/prepared.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if test -s "$out/verified.sha256";then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
if [[ ! -s "$out/progress0.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then exit 0;fi
run(){
    test ! -e "$out/stop" && test ! -e work/runs/maps-v1/stop || return 75
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        nice -n 17 python -u -m scripts.change_islands "$1"
}
pids=()
for part in {0..7};do
    test ! -s "$out/worker$part.json" || continue
    run "$part" >>"logs/maps-cd-islands-134-$part.log" 2>&1 &
    pids+=($!)
    sleep 5
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=$?;done
if [[ "$rc" -ne 0 ]];then exit "$rc";fi
run score
run check
cd "$out"
sha256sum plan.json prepared.json private-roster.json worker{0..7}.json audit.json >verified.tmp
sha256sum -c verified.tmp
mv verified.tmp verified.sha256
