#!/usr/bin/env bash
# Wait for the original six-worker owner. Never start workers or write to cd-fusion.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
source_dir="$base/cd-fusion"
out="$base/temporal-audit"
test -s "$out/plan.json"
test -f "$source_dir/run.lock"
exec 9>>"$out/run.lock"
flock -n 9 || exit 0
if [[ -s "$out/verified.sha256" ]]; then
  (cd "$out" && sha256sum -c verified.sha256)
  exit 0
fi
ready(){
  for d in "$base" "$base/cd-encoding" "$base/cd-vision" "$source_dir" "$out"; do
    test ! -e "$d/stop" || exit 75
  done
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
}
echo "Waiting for complete scores and release of the original evaluation lock"
exec 8<"$source_dir/run.lock"
until flock -sn 8; do
  ready
  [[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
  sleep 90
done
if [[ ! -s "$source_dir/scores.json" ]]; then
  echo "Source exited without a full report. Check original validation." >&2
  exit 1
fi
[[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
for task in score check; do
  ready
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nice -n 16 python -u -m scripts.temporal_audit "$task"
done
ready
(
  cd "$out"
  sha256sum plan.json scores.json ../cd-fusion/scores.json ../cd-fusion/inference.json > verified.sha256.tmp
  sha256sum -c verified.sha256.tmp
  mv verified.sha256.tmp verified.sha256
)
echo "Paired replay complete"
