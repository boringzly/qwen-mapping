#!/usr/bin/env bash
# Run from the project root on the training host.
set -euo pipefail
umask 077
root=work/runs/adaptive-v1
log=logs/adaptive-v1
mode=${1:-status}
if [[ $mode == status ]]; then
  date -u
  for name in replay adaptive; do
    state=waiting
    if [[ -e $root/$name.state ]]; then state=$(cat "$root/$name.state"); fi
    echo "$name $state"
    if [[ $state == train && -s $root/$name/logging.jsonl ]]; then tail -1 "$root/$name/logging.jsonl"; fi
    if [[ -d $root/$name ]]; then find "$root/$name" -name checked.json -printf '%h\n' | sort; fi
  done
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
  exit 0
fi
[[ $mode == train ]] || exit 2
mkdir -p "$root"
exec 9>"$log.lock"
flock -n 9 || { echo "Already active"; exit 2; }
[[ ! -e "$root/complete" ]] || { echo "Already complete"; exit 0; }
run() {
  tools/container env "CUDA_VISIBLE_DEVICES=$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m scripts.adaptive_experiment "$2"
}
run "" verify
lane() {
  local gpu=$1 name=$2 free
  if [[ -e $root/$name.state && $(cat "$root/$name.state") == complete ]]; then return 0; fi
  free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
  if [[ ! $free =~ ^[0-9]+$ ]] || ((free < 23000)); then echo "GPU $gpu busy"; return 3; fi
  run "$gpu" "$name" >>"$log.$name.log" 2>&1
}
lane 0 replay & first=$!
lane 1 adaptive & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Inspect logs"; exit 1; fi
touch "$root/complete"
date -u
echo complete
