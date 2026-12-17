#!/usr/bin/env bash
# After both lanes release their GPUs, verify the interventions and build the offline report.
set -euo pipefail
umask 077
root=work/runs/adaptive-v1
exec 9>logs/adaptive-v1.report.lock
flock -n 9 || { echo "Report already active"; exit 2; }
until [[ -e $root/complete ]]; do
  if ((SECONDS > 21600)); then echo "Check study status"; exit 3; fi
  sleep 30
done
if [[ ! -e $root/diagnostic.json ]]; then
  free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
  if [[ ! $free =~ ^[0-9]+$ ]] || ((free < 13600)); then echo "GPU 0 busy"; exit 3; fi
  tools/container env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    bash -ec 'python -u -m scripts.adaptive_diagnostic && python -u -m scripts.adaptive_report'
else
  tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m scripts.adaptive_report
fi
echo complete
