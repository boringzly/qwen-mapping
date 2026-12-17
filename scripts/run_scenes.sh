#!/usr/bin/env bash
# Separate the new evaluation from the fixed-budget substitution runs.
set -euo pipefail
umask 077
root=work/runs/seg-scenes-v1
log=logs/seg-scenes-v1
mode=${1:-status}
if [[ "$mode" == status ]]; then
  date -u
  for f in "$root"/*.state; do
    [[ -f $f ]] || continue
    name=$(basename "$f" .state)
    echo "$name $(cat "$f")"
    if [[ $(cat "$f") == train && -s "$root/$name/logging.jsonl" ]]; then tail -1 "$root/$name/logging.jsonl"; fi
  done
  if [[ -d $root ]]; then find "$root" -name checked.json -printf '%h\n' | sort; fi
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
  exit 0
fi
[[ $mode == controls || $mode == train ]] || exit 2
mkdir -p "$root"
exec 9>"$log.$mode.lock"
flock -n 9 || { echo "Already active"; exit 2; }
[[ ! -f "$root/$mode.complete" ]] || { echo "$mode complete"; exit 0; }
if [[ $mode == train ]]; then
  until [[ -f "$root/controls.complete" && -f work/runs/native-v1/complete ]]; do
    if (( SECONDS > 14400 )); then echo "Check controls and native runs"; exit 3; fi
    sleep 30
  done
  if [[ -f logs/native-v1.language.log ]]; then
    until grep -qx complete logs/native-v1.language.log; do
      if (( SECONDS > 16200 )); then echo "Check language runs"; exit 3; fi
      sleep 20
    done
  fi
  tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python -m scripts.scene_experiment verify
fi
lane() {
  local gpu=$1 free name limit=13600
  shift
  if [[ $mode == train ]]; then limit=23000; fi
  for name in "$@"; do
    while true; do
      free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
      if [[ $free =~ ^[0-9]+$ ]] && (( free > limit )); then break; fi
      if (( SECONDS > 17000 )); then echo "GPU busy"; return 3; fi
      sleep 10
    done
    tools/container env "CUDA_VISIBLE_DEVICES=$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u -m scripts.scene_experiment "$name" >>"$log.$name.log" 2>&1
  done
}
if [[ $mode == controls ]]; then
  lane 0 equal native & first=$!
  lane 1 deep focus & second=$!
else
  lane 0 half & first=$!
  lane 1 fresh & second=$!
fi
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Inspect $mode logs"; exit 1; fi
touch "$root/$mode.complete"
date -u
echo complete
