#!/usr/bin/env bash
# Wait for a verified local mirror. A retry can reuse completed examples.
set -euo pipefail
umask 077
runner="$(dirname "$0")/flux_container.sh"
root=work/runs/maps-v1/flux
exec 7>>logs/maps-flux.lock
flock -n 7 || exit 3
if test -s "$root/summary.json";then exit 0;fi
while ! grep -q '^All five verified$' "${1:?download log}"; do
  test ! -e work/runs/maps-v1/stop || exit 75
  if grep -q 'download incomplete\|Traceback' "$1";then exit 1;fi
  sleep 15
done
test -s "$root/plan.json" || bash "$runner" python -u -m scripts.map_panel prepare
pids=()
for i in 0 1;do
  if test ! -s "$root/worker$i.json";then
    bash "$runner" python -u -m scripts.map_panel "$i" >> "logs/maps-flux-$i.log" 2>&1 &
    pids+=("$!")
    sleep 3
  fi
done
bash "$runner" python -u -m scripts.map_panel publish >>logs/maps-flux-publish.log 2>&1 &
publisher=$!
exit_code=0
for p in "${pids[@]}"; do wait "$p" || exit_code=1;done
if [[ $exit_code -eq 1 ]];then
  kill -TERM "$publisher" 2>/dev/null || true
  wait "$publisher" || true
  exit 1
fi
wait "$publisher"
test -s "$root/summary.json"
