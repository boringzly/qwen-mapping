#!/usr/bin/env bash
# Run at the server project root. Each paired experiment uses one GPU.
set -euo pipefail
umask 077
action=${1:-status}
arm=${2:-mixed}
gpu=${3:-0}
[[ $gpu =~ ^[0-9]+$ ]] || exit 2
case "$arm" in
  512|768) data=cd-baseline-v1; checkpoint=full$arm-v1 ;;
  mixed|positive) data=cd-pilot-v2/$arm; checkpoint=cd-$arm-v1 ;;
  *) exit 2 ;;
esac
run=cd-$arm-v1
log=logs/$run
if [[ $action == status ]]; then
  date -u
  tail -1 logs/change-index-v1.log || true
  if [[ -s data/change-index-v1/complete.json ]]; then echo "index complete"; fi
  if [[ -s logs/cd-full-v1.prepare.log ]]; then tail -4 logs/cd-full-v1.prepare.log; fi
  for name in 512 768 mixed positive; do
    prefix=logs/cd-$name-v1
    if [[ -s "$prefix.state" ]]; then
      echo "$name $(cat "$prefix.state")"
      if ! flock -n "$prefix.lock" true; then echo "running"; fi
      if [[ -s work/runs/cd-$name-v1/logging.jsonl ]]; then
        tail -1 work/runs/cd-$name-v1/logging.jsonl
      fi
    fi
  done
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
  exit 0
fi
exec 9>"$log.lock"
flock -n 9 || exit 2
if [[ $action == train ]]; then
  [[ $checkpoint == "$run" && ! -e work/runs/$run ]] || exit 2
elif [[ $action == evaluate ]]; then
  [[ -s work/runs/$checkpoint/final/rs.safetensors && ! -e work/runs/$run/validation ]] || exit 2
else
  echo "Usage: $0 status | train mixed|positive GPU | evaluate 512|768|mixed|positive GPU"
  exit 2
fi
state() { echo "$(date -u +%FT%TZ) $1" >"$log.state"; }
phase=preflight
trap 'if (( $? != 0 )); then state "failed-$phase"; fi' EXIT
state "$phase"
(cd data/"$data" && sha256sum -c SHA256SUMS)
echo "7a8f92b2ad74449dd60fb6742e44a99d156cd43fefb3a65634b840978f4ad615  data/$data/instructions_val.jsonl" | sha256sum -c -
runner=(tools/container env "CUDA_VISIBLE_DEVICES=$gpu" python mapping.py)
if [[ $action == train ]]; then
  echo "b54c16ae853833d96fd4f9b67f71c930f51856b14092e582e9492044c1e8f744  work/runs/full768-v1/final/rs.safetensors" | sha256sum -c -
  phase=train
  state "$phase"
  "${runner[@]}" train --model /models/Qwen3-VL-4B-Instruct --init-from runs/full768-v1/final \
    --data "/data/$data" --size 768 --vision-layers 4 --multiscale --pair-queries \
    --pair-weight 0.25 --external-eval --vision-lr 1e-6 --lr 3e-5 --warmup-ratio 0.05 \
    --balance-sources --segment-pos-weight 2 --change-pos-weight 8 --box-iou-weight 1 \
    --center-pos-weight 2 --no-checkpoint-text --accumulate 4 --workers 2 --epochs 1 \
    --out "runs/$run" >"$log.train.log" 2>&1
fi
phase=validation
state "$phase"
"${runner[@]}" evaluate --checkpoint "runs/$checkpoint/final" --data "/data/$data" --split val \
  --threshold 0.3 --out "runs/$run/validation" >"$log.validation.log" 2>&1
test -s "work/runs/$run/validation/result.json"
state complete
