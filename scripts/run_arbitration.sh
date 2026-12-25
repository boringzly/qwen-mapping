#!/usr/bin/env bash
# Only CPU, existing frozen predictions and an independent lock. No training or GPU queue changes.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/arbitration"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/summary.json" || exit 0
check_ready(){
  for d in "$root" "$root/registered" "$root/land-fusion" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 83886080 ]] || exit 75
  [[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
}
run(){
  check_ready
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 12 python -u -m "$@"
}
run scripts.map_arbitration prepare
echo "Waiting for the final three-map validation"
while ! grep -qs '"stage": "complete"' "$root/land-fusion/status.json"; do
  check_ready
  sleep 30
done
if [[ ! -s "$root/land-fusion-audit.json" ]]; then
  run scripts.land_detail_audit --fusion
fi
echo "Waiting for the complete Qwen and SAM comparison"
while [[ ! -s "$root/registered/summary.json" ]]; do
  check_ready
  sleep 30
done
run scripts.map_arbitration score
