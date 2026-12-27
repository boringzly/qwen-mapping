#!/usr/bin/env bash
# Independent CPU-only work, training data already cached by the finished cd-fusion run.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
out=work/runs/maps-v1/cd-balance
test -s "$out/smoke.json"
exec 9>>"$out/run.lock"
flock -n 9 || exit 3
if test -s "$out/verified.sha256"; then
  (cd "$out" && sha256sum -c verified.sha256)
  exit 0
fi
if [[ ! -s "$out/step.pt" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
run(){
  test ! -e "$out/stop" && test ! -e work/runs/maps-v1/stop || return 75
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONFAULTHANDLER=1 \
    nice -n 16 python -u -m "scripts.$1" "$2"
}
if [[ ! -s "$out/inference.json" ]]; then run temporal_balance train; fi
run temporal_balance verify
pids=()
for part in {0..7}; do
  test ! -s "$out/worker$part.json" || continue
  run temporal_balance_eval "$part" >>"logs/maps-cd-balance-val-$part.log" 2>&1 &
  pids+=($!)
  sleep 4
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ $rc -ne 0 ]]; then exit "$rc"; fi
run temporal_balance_eval score
run temporal_balance_eval check
cd "$out"
sha256sum plan.json smoke.json inference.json train.json audit.json worker{0..7}.json > verified.sha256.tmp
sha256sum -c verified.sha256.tmp
mv verified.sha256.tmp verified.sha256
