#!/usr/bin/env bash
# Optional routing ablation after the two visual experiments. Never overwrite a source run.
set -euo pipefail
umask 077
root=work/runs/native-v1
mode=${1:-language}
[[ $mode == language || $mode == blend ]] || exit 2
exec 9>logs/native-v1.language.lock
flock -n 9 || { echo "Language experiment already active"; exit 2; }
while [[ ! -e "$root/complete" ]]; do
  if (( SECONDS > 14400 )); then echo "Visual queue incomplete"; exit 3; fi
  sleep 30
done
lane() {
  local gpu=$1 name=$2 dest="runs/native-v1/$2-$mode"
  local -a image=(tools/container env "CUDA_VISIBLE_DEVICES=$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u)
  local free limit=23000
  local -a options=()
  if [[ $mode == blend ]]; then
    limit=13600
    options+=(--conservative)
  fi
  while true; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ $free =~ ^[0-9]+$ ]] && (( free > limit )); then break; fi
    if (( SECONDS > 15600 )); then echo "GPU $gpu busy"; return 4; fi
    sleep 15
  done
  if [[ ! -s work/$dest/routing.json ]]; then
    "${image[@]}" -m scripts.route_language "$name" "${options[@]}"
  fi
  if [[ ! -s work/$dest/wording.json ]]; then
    "${image[@]}" -m scripts.wording_probe "$dest" "$dest/wording.json"
  fi
  if [[ ! -s work/$dest/pilot/result.json ]]; then
    "${image[@]}" mapping.py evaluate --checkpoint "$dest/final" --data /data/cd-baseline-v1 \
      --threshold .3 --split val --out "$dest/pilot"
  fi
  echo "$name $mode complete"
}
lane 0 native >>"logs/native-v1.native-$mode.log" 2>&1 & first=$!
lane 1 focus >>"logs/native-v1.focus-$mode.log" 2>&1 & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Check language logs"; exit 1; fi
date -u
echo "complete"
