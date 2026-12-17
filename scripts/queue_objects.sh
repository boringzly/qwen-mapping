#!/usr/bin/env bash
# Queue the study behind the two adaptive lanes, interventions and private export.
set -euo pipefail
umask 077
exec 8>logs/objects-queue.lock
flock -n 8 || { echo 'Queue already active'; exit 2; }
prev=work/runs/adaptive-v1
out=work/runs/objects-v1
until [[ -f $prev/complete && -s $prev/RESULTS.md && -s $prev/review/review.tar &&
         $(tail -1 logs/adaptive-v1.report.log) == complete && $(tail -1 logs/adaptive-review.log) == complete ]]; do
  if ((SECONDS > 18000)); then echo 'Inspect previous evaluation'; exit 3; fi
  sleep 45
done
# Optional pre-staged source archive, installed only after the earlier jobs exit.
if [[ $# -ne 0 ]]; then
  [[ $# -eq 2 && $1 =~ ^logs/objects-release-[0-9]+\.tar$ && $2 =~ ^[a-f0-9]{64}$ ]] || exit 4
  echo "$2  $1" | sha256sum -c -
  tar -xf "$1" -C work --no-same-owner
fi
if [[ ! -e $out/complete ]]; then
  echo "$(date -u) Starting ten-source study"
  tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m scripts.object_report --watch >>logs/objects-dashboard.log 2>&1 8>&- &
  watcher=$!
  trap 'kill "$watcher" 2>/dev/null || true' EXIT
  bash work/scripts/run_objects.sh train >>logs/objects-v1.log 2>&1
  wait "$watcher"
  trap - EXIT
fi
tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u -m scripts.object_report
if [[ ! -s $out/private-gallery.json ]]; then
  free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ $free =~ ^[0-9]+$ ]] && ((free >= 13500)) || { echo 'GPU 0 busy'; exit 3; }
  tools/container env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m scripts.object_gallery
fi
echo complete
