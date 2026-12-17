#!/usr/bin/env bash
# Optional routing ablation after the two visual experiments. Never overwrite a source run.
set -euo pipefail
umask 077
root=work/runs/native-v1
exec 9>logs/native-v1.language.lock
flock -n 9 || { echo "Language experiment already active"; exit 2; }
while [[ ! -e "$root/complete" ]]; do
  if (( SECONDS > 14400 )); then echo "Visual queue incomplete"; exit 3; fi
  sleep 30
done
lane() {
  local gpu=$1 name=$2 dest="runs/native-v1/$2-language"
  local -a image=(tools/container env "CUDA_VISIBLE_DEVICES=$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u)
  local used
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ $used =~ ^[0-9]+$ ]] && (( used < 512 )) || { echo "GPU $gpu busy"; return 4; }
  if [[ ! -s work/$dest/routing.json ]]; then
    "${image[@]}" -m scripts.route_language "$name"
  fi
  if [[ ! -s work/$dest/wording.json ]]; then
    "${image[@]}" -m scripts.wording_probe "$dest" "$dest/wording.json"
  fi
  if [[ ! -s work/$dest/pilot/result.json ]]; then
    "${image[@]}" mapping.py evaluate --checkpoint "$dest/final" --data /data/cd-baseline-v1 \
      --threshold .3 --split val --out "$dest/pilot"
  fi
  echo "$name language complete"
}
lane 0 native >>logs/native-v1.native-language.log 2>&1 & first=$!
lane 1 focus >>logs/native-v1.focus-language.log 2>&1 & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Check language logs"; exit 1; fi
date -u
echo "complete"
