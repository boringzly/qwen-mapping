#!/usr/bin/env bash
# Read only complete archives. Do not train, run the encoders or acquire any GPU.
set -euo pipefail
umask 077
source_name=$1
[[ "$source_name" == rgb_vae || "$source_name" == match ]] || exit 2
base=work/runs/maps-v1
dir="$base/decision-$source_name"
script=$(cd "$(dirname "$0")" && pwd)
test -s "$dir/plan.json"
exec 9>>"$dir/run.lock"
flock -n 9 || exit 3
if [[ -s "$dir/verified.sha256" ]]; then
  (cd "$dir" && sha256sum -c verified.sha256)
  exit 0
fi
guard(){
  test ! -e "$base/stop" && test ! -e "$dir/stop" || exit 75
  [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
}
guard
if [[ "$source_name" == match ]]; then
  echo "Waiting for the complete paired temporal audit"
  exec 8<"$base/temporal-audit/run.lock"
  until flock -sn 8; do
    guard
    test ! -e "$base/temporal-audit/stop" || exit 75
    [[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
    sleep 90
  done
  (cd "$base/temporal-audit" && sha256sum -c verified.sha256)
fi
[[ $(date -u +%Y%m%d%H%M) -lt 202612280000 ]] || exit 0
for stage in score check; do
  guard
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nice -n 16 python -u -m scripts.decision_review "$source_name" "$stage"
done
cd "$dir"
sha256sum plan.json audit.json > verified.sha256.tmp
sha256sum -c verified.sha256.tmp
mv verified.sha256.tmp verified.sha256
