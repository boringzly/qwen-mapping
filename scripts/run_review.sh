#!/usr/bin/env bash
# A separate, private export. Run only after the two scored lanes finish.
set -euo pipefail
umask 077
exec 9>logs/adaptive-review.lock
flock -n 9 || { echo "Private export active"; exit 2; }
root=work/runs/adaptive-v1
until [[ -e $root/complete ]]; do
  if ((SECONDS > 21600)); then echo "Check study status"; exit 3; fi
  sleep 30
done
if [[ -f $root/review/review.tar ]]; then echo "Already exported"; exit 0; fi
free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ ! $free =~ ^[0-9]+$ ]] || ((free < 13600)); then echo "GPU 1 busy"; exit 3; fi
tools/container env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  bash -ec 'python -u -m scripts.model_summary runs/adaptive-v1/adaptive/final && python -u -m scripts.review_cases predict'
echo complete
