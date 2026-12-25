#!/usr/bin/env bash
# Isolated CPU-only four-step editing study. Never consumes a validation label during generation.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/maps-v1
out="$root/flux-draft"
test ! -s "$out/audit.json" || exit 0
test ! -e "$root/stop" && test ! -e "$out/stop" || exit 75
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
if [[ ! -s "$out/status.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
    nice -n 15 python -u -m scripts.flux_draft run
