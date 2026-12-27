#!/usr/bin/env bash
# Wait for verified masks. Only the paired, post-inference CPU replay is new.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-components
parent=work/runs/maps-v1/cd-balance
test -s "$out/smoke.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if [[ -s "$out/verified.sha256" ]];then
    (cd "$out" && sha256sum -c verified.sha256)
    exit 0
fi
ready(){
    for s in "$out" "$parent" work/runs/maps-v1 work/runs/transfer-v1;do
        [[ ! -e "$s/stop" ]] || exit 75
    done
    [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
}
echo "Waiting for eight verified parent parts"
while [[ ! -s "$parent/verified.sha256" ]];do
    ready
    if [[ $(date -u +%Y%m%d%H%M) -ge 202612280000 ]];then echo "Window closed";exit 0;fi
    if flock -n "$parent/run.lock" true && [[ ! -s "$parent/verified.sha256" ]];then
        echo "Parent is inactive and unverified";exit 4
    fi
    sleep 90
done
ready
(cd "$parent" && test "$(wc -l < verified.sha256)" -eq 13 && sha256sum -c verified.sha256)
if [[ $(date -u +%Y%m%d%H%M) -ge 202612280000 && ! -s "$out/status.json" ]];then exit 0;fi
for action in score check;do
    if [[ "$action" == score && -s "$out/audit.json" ]];then continue;fi
    ready
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        nice -n 16 python -u -m scripts.change_components "$action"
done
cd "$out"
sha256sum plan.json smoke.json audit.json >verified.tmp
sha256sum -c verified.tmp
mv verified.tmp verified.sha256
