#!/usr/bin/env bash
# Run at the authorized server project root. Existing checked stages are reused.
set -euo pipefail
umask 077
root=work/runs/native-v1
mode=${1:-status}
if [[ $mode == status ]]; then
  date -u
  for file in "$root"/*.state; do
    [[ -f "$file" ]] || continue
    cat "$file"
    read -r timestamp name phase <"$file"
    if [[ "$phase" == train && -s "$root/$name/logging.jsonl" ]]; then tail -1 "$root/$name/logging.jsonl"; fi
  done
  if [[ -d "$root" ]]; then find "$root" -name checked.json -printf '%h\n' | sort; fi
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
  exit 0
fi
[[ $mode == start || $mode == resume ]] || exit 2
exec 9>logs/native-v1.lock
flock -n 9 || { echo "Queue already active"; exit 2; }
mkdir -p "$root"
if [[ "$mode" == start && ( -d "$root/native" || -d "$root/focus" ) ]]; then
  echo "Candidates already exist. Check status before resuming."
  exit 2
fi
[[ ! -f "$root/complete" ]] || { echo "Queue complete"; exit 0; }
(cd data/cd-ratio-v1/equal && sha256sum -c SHA256SUMS)
lane() {
  local gpu=$1 control=$2 candidate=$3 name used
  while true; do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ $used =~ ^[0-9]+$ ]] && (( used < 512 )); then break; fi
    if (( SECONDS > 7200 )); then echo "GPU $gpu busy"; return 2; fi
    sleep 15
  done
  for name in "$control" "$candidate"; do
    tools/container env "CUDA_VISIBLE_DEVICES=$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      python -u -m scripts.native_experiment "$name" >>"logs/native-v1.$name.log" 2>&1
  done
}
lane 0 equal native & first=$!
lane 1 deep focus & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Check lane logs"; exit 1; fi
touch "$root/complete"
date -u
