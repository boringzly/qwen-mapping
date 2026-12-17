#!/usr/bin/env bash
# Run on the training host. Each stage gets a fresh isolated container.
set -euo pipefail
umask 077
root=work/runs/objects-v1
log=logs/objects-v1
mode=${1:-status}
mkdir -p "$root"
if [[ $mode == status ]]; then
  date -u
  for name in before fixed mixed; do
    phase=waiting
    if [[ -f $root/$name.state ]]; then phase=$(cat "$root/$name.state"); fi
    echo "$name $phase"
    if [[ $phase == train && -s $root/$name/logging.jsonl ]]; then tail -1 "$root/$name/logging.jsonl"; fi
    if [[ -d $root/$name ]]; then find "$root/$name" -name checked.json -printf '%h\n' | sort; fi
  done
  nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
  exit 0
fi
[[ $mode == train ]] || exit 2
exec 9>"$log.lock"
flock -n 9 || { echo "Already active"; exit 2; }
[[ ! -e $root/complete ]] || { echo "Already complete"; exit 0; }
[[ -s work/runs/adaptive-v1/RESULTS.md && -s work/runs/adaptive-v1/review/review.tar ]] || {
  echo "Finish and verify adaptive studies first"; exit 3; }
run() {
  tools/container env "CUDA_VISIBLE_DEVICES=$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m scripts.object_experiment "${@:2}"
}
run "" verify
lane() {
  local gpu=$1 name=$2 phase free required
  shift 2
  if [[ -f $root/$name.state && $(cat "$root/$name.state") == complete ]]; then return 0; fi
  for phase in "$@"; do
    required=13500
    if [[ $phase == train ]]; then required=23000; fi
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ ! $free =~ ^[0-9]+$ ]] || ((free < required)); then echo "GPU $gpu busy"; return 3; fi
    echo "$phase" >"$root/$name.state"
    echo "$(date -u) $name $phase"
    run "$gpu" "$name" "$phase" >>"$log.$name.log" 2>&1
  done
  echo complete >"$root/$name.state"
}
study() {
  if [[ $1 == 1 ]]; then lane 1 before new; fi
  lane "$1" "$2" train new scenes pilot legacy queries change
}
study 0 fixed & first=$!
study 1 mixed & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Inspect logs"; exit 1; fi
touch "$root/complete"
echo complete
