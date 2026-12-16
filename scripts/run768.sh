#!/usr/bin/env bash
# Run from the server workspace containing tools/container and work/.
set -euo pipefail
umask 077
mode=${1:-status}
run=${RUN_NAME:-full768-v1}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out=work/runs/$run
log=logs/$run
if [[ "$mode" == status ]]; then
  date -u
  if [[ -s "$log.state" ]]; then
    cat "$log.state"
    if ! flock -n "$log.lock" true; then echo "pipeline running"; else echo "pipeline stopped"; fi
  else
    echo "no recorded run"
  fi
  if [[ -s "$out/logging.jsonl" ]]; then tail -1 "$out/logging.jsonl"; fi
  if [[ -d "$out" ]]; then ls -1 "$out"; fi
  for f in "$log.train.log" "$log.validation.log" "$log.pilot-validation.log"; do
    if [[ -f "$f" ]]; then echo "$f"; tail -2 "$f" | cut -c1-260; fi
  done
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
  exit 0
fi
case "$mode" in
  start) [[ ! -e "$out" ]] || { echo "Output already exists"; exit 2; } ;;
  resume) [[ "${2:-}" =~ ^checkpoint-[0-9]+$ && -s "$out/$2/optimizer.pt" && -s "$out/$2/trainer_state.json" && ! -e "$out/final" ]] || exit 2 ;;
  evaluate) [[ -s "$out/final/rs.json" && -s "$out/final/rs.safetensors" ]] || exit 2 ;;
  *) echo "Usage: $0 status | start | resume checkpoint-N | evaluate"; exit 2 ;;
esac
mkdir -p logs
exec 9>"$log.lock"
flock -n 9 || { echo "Run already active"; exit 2; }
state() {
  printf '%s %s pid=%s\n' "$(date -u +%FT%TZ)" "$1" "$$" >"$log.state.tmp"
  mv "$log.state.tmp" "$log.state"
}
phase=preflight
trap 'code=$?; if (( code != 0 )); then state "failed-$phase-$code"; fi' EXIT
state "$phase"
[[ -x tools/container && -f data/blue17/SHA256SUMS ]]
(cd data/blue17 && sha256sum -c SHA256SUMS)
runner=(tools/container torchrun --nnodes=1 "--nproc-per-node=${NPROC:-2}" --master-addr=127.0.0.1 --master-port=29561 mapping.py)
if [[ "$mode" != evaluate ]]; then
  init=(--init-from runs/blue-pilot2/final)
  if [[ "$mode" == resume ]]; then init=(--resume "runs/$run/$2"); fi
  phase=train
  state "$phase"
  "${runner[@]}" train --model /models/Qwen3-VL-4B-Instruct "${init[@]}" \
    --data /data/blue17 --size 768 --vision-layers 4 --multiscale --pair-queries \
    --pair-weight 0.25 --external-eval --vision-lr 5e-6 --lr 1.5e-4 --warmup-ratio 0.03 \
    --balance-sources --segment-pos-weight 2 --change-pos-weight 8 --box-iou-weight 1 \
    --center-pos-weight 2 --no-checkpoint-text --accumulate 2 --workers 2 --save-steps 500 \
    --epochs 1 --out "runs/$run" >>"$log.train.log" 2>&1
fi
for phase in validation pilot-validation; do
  if [[ -s "$out/$phase/result.json" ]]; then continue; fi
  dataset=/data/blue17
  if [[ "$phase" == pilot-validation ]]; then dataset=/data/blue17/pilot2; fi
  state "$phase"
  "${runner[@]}" evaluate --checkpoint "runs/$run/final" --data "$dataset" --split val \
    --threshold 0.3 --extra-thresholds 0.15 0.2 0.25 0.4 --out "runs/$run/$phase" >>"$log.$phase.log" 2>&1
  test -s "$out/$phase/result.json"
done
state complete
