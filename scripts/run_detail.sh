#!/usr/bin/env bash
# Start one lane per GPU. The previous queue releases each GPU independently.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
[[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
study=${2:-detail}
[[ "$study" == detail || "$study" == rescue || "$study" == cascade || "$study" == query || "$study" == scale ]] || exit 2
root=work/runs/$study-v1
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 7>>"logs/$study-$gpu.lock"
flock -n 7 || exit 3
if [[ -f "$root/lane$gpu.finished" ]]; then exit 0; fi
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
pause_if_needed(){
  if [[ ( $study == cascade || $study == query || $study == scale ) && ( -e work/runs/balance-v1/stop || -e work/runs/rescue-v1/stop ) ]] ||
     [[ ( $study == query || $study == scale ) && -e work/runs/cascade-v1/stop ]] ||
     [[ $study == scale && -e work/runs/query-v1/stop ]]; then
    mark "lane$gpu" paused
    exit 75
  fi
  if [[ -e "$root/stop" || -e work/runs/detail-v1/stop || -e work/runs/atlas-v1/stop || -e work/runs/zoom-v1/stop ]] ||
     [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then
    mark "lane$gpu" paused
    exit 75
  fi
}
plan=$(bash "$runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m "scripts.$study" lane "$gpu")
read -ra jobs <<< "$plan"
if [[ $study == scale ]]; then
  [[ ${#jobs[@]} == 2 ]]
elif [[ $study == cascade || $study == query ]]; then
  [[ ${#jobs[@]} == 3 ]]
else
  [[ ${#jobs[@]} == 4 ]]
fi
mark "lane$gpu" waiting
prior=(atlas zoom)
if [[ "$study" == rescue ]]; then prior+=(detail); fi
if [[ "$study" == cascade ]]; then prior+=(detail rescue balance); fi
if [[ "$study" == query ]]; then prior+=(detail rescue balance cascade); fi
if [[ "$study" == scale ]]; then prior+=(detail rescue balance cascade query); fi
for queue in "${prior[@]}"; do
  prev=work/runs/$queue-v1/lane$gpu
  while [[ ! -f "$prev.finished" ]]; do
    pause_if_needed
    if grep -qE '^(incomplete|blocked|paused)$' "$prev.state"; then
      mark "lane$gpu" blocked
      exit 4
    fi
    sleep 30
  done
done
if [[ $study == scale ]]; then
  exec 10>>"logs/query-$gpu.lock"
  if [[ $(cat "work/runs/query-v1/lane$gpu.state") != complete ]] || ! flock -w 120 10; then
    mark "lane$gpu" blocked
    exit 3
  fi
fi
if [[ $study == query || $study == scale ]]; then
  exec 3>>"logs/cascade-$gpu.lock"
  if [[ $(cat "work/runs/cascade-v1/lane$gpu.state") != complete ]] || ! flock -w 120 3; then
    mark "lane$gpu" blocked
    exit 3
  fi
fi
if [[ $study == cascade || $study == query || $study == scale ]]; then
  exec 4>>"logs/balance-$gpu.lock"
  exec 5>>"logs/rescue-$gpu.lock"
  exec 6>>"logs/detail-$gpu.lock"
  for fd in 4 5 6; do flock -n "$fd" || { mark "lane$gpu" blocked; exit 3; }; done
fi
exec 8>>"logs/atlas-$gpu.lock"
exec 9>>"logs/refine-$gpu.lock"
if ! flock -w 120 8 || ! flock -w 120 9; then mark "lane$gpu" blocked; exit 3; fi
for name in "${jobs[@]}"; do
  for phase in train segment change legacy; do
    if [[ -f "$root/$name.$phase.done" ]]; then continue; fi
    pause_if_needed
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 500 ]]; then mark "lane$gpu" blocked; exit 3; fi
    mark "lane$gpu" running
    mark "$name" "$phase"
    echo "$(date -u) GPU $gpu $name $phase"
    if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
      python -u -m "scripts.$study" "$name" "$phase" >>"logs/$study-$name-$phase.log" 2>&1 </dev/null; then
      mark "$name" "failed-$phase"
      mark "lane$gpu" incomplete
      exit 1
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
  echo "$(date -u) completed $name"
done
mark "lane$gpu" complete
touch "$root/lane$gpu.finished"
