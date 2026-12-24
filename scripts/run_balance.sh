#!/usr/bin/env bash
# Independent per-GPU tail after this GPU's four rescue jobs and deferred detail job.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
[[ $gpu == 0 || $gpu == 1 ]] || exit 2
root=work/runs/balance-v1
prev=work/runs/detail-v1
rc=work/runs/rescue-v1
runner="$(dirname "$0")/atlas_container.sh"
exec 7>>"logs/balance-$gpu.lock"
flock -n 7 || exit 3
if [[ -f $root/lane$gpu.finished ]]; then exit 0; fi
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
halt(){
  mark "lane$gpu" "$1"
  echo "$(date -u) GPU $gpu $1"
  exit "$2"
}
check_pause(){
  for d in "$root" "$prev" "$rc" work/runs/{atlas,zoom}-v1; do
    if [[ -e $d/stop ]]; then halt paused 75; fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then halt blocked 3; fi
}
plan=$(bash "$runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m scripts.balance lane "$gpu")
read -r deadline first second extra <<< "$plan"
[[ $deadline =~ ^[0-9]+$ && -n $first && -n $second && -z $extra ]]
mark "lane$gpu" waiting
echo "$(date -u) GPU $gpu waiting for current lane, then $first $second, admission ends $deadline"
# The old detail/stop hard link is intentional while the active jobs hand over.
# Never remove or bypass it. Check all pause files before taking GPU work.
while [[ ! -f $prev/lane$gpu.finished ]]; do
  if [[ -e $root/stop ]]; then halt paused 75; fi
  if (( $(date +%s) >= deadline )); then break; fi
  sleep 30
done
claimed=0
for name in "$first" "$second"; do
  if [[ -f $root/$name.legacy.done ]]; then mark "$name" complete; continue; fi
  if [[ ! -f $root/$name.train.done && ! -e $root/$name.plan.json ]] && (( $(date +%s) >= deadline )); then
    mark "$name" deferred
    echo "$(date -u) GPU $gpu $name deferred at cutoff"
    continue
  fi
  if (( ! claimed )); then
    check_pause
    [[ -f $prev/lane$gpu.finished && $(cat "$prev/lane$gpu.state") == complete &&
       $(cat "$rc/lane$gpu.state") == complete ]] || halt blocked 3
    exec 5>>"logs/rescue-$gpu.lock"
    exec 6>>"logs/detail-$gpu.lock"
    exec 8>>"logs/atlas-$gpu.lock"
    exec 9>>"logs/refine-$gpu.lock"
    for fd in 5 6 8 9; do flock -w 120 "$fd" || halt blocked 3; done
    claimed=1
  fi
  for phase in train segment change legacy; do
    if [[ -f $root/$name.$phase.done ]]; then continue; fi
    check_pause
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ $used =~ ^[0-9]+$ && $used -lt 500 ]] || halt blocked 3
    if [[ $phase == train && ! -e $root/$name.plan.json ]] && (( $(date +%s) >= deadline )); then
      mark "$name" deferred
      continue 2
    fi
    mark "lane$gpu" running
    mark "$name" "$phase"
    echo "$(date -u) GPU $gpu $name $phase"
    if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
        python -u -m scripts.balance "$name" "$phase" >>"logs/balance-$name-$phase.log" 2>&1 </dev/null; then
      mark "$name" "failed-$phase"
      halt incomplete 1
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
done
mark "lane$gpu" complete
touch "$root/lane$gpu.finished"
echo "$(date -u) GPU $gpu closed"
