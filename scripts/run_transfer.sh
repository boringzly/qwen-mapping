#!/usr/bin/env bash
# Per-GPU handover from scale-v1. Never preempt another process.
set -euo pipefail
umask 077
gpu=${1:?lane}
[[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
root=work/runs/transfer-v1
maps=work/runs/maps-v1
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 7>>"logs/transfer-$gpu.lock"
flock -n 7 || exit 3
test ! -e "$root/lane$gpu.finished" || exit 0
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
pause_if_needed(){
  for s in transfer maps scale query cascade balance rescue detail atlas zoom;do
    if [[ -e work/runs/$s-v1/stop ]];then mark "lane$gpu" paused;exit 75;fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "lane$gpu" paused;exit 75;fi
}
check_free(){
  pause_if_needed
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 500 ]];then mark "lane$gpu" blocked; exit 3; fi
}
plan=$(bash "$runner" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python -m scripts.map_joint lane "$gpu")
read -ra jobs <<< "$plan"
[[ ${#jobs[@]} == 11 ]]
mark "lane$gpu" waiting
prev=work/runs/scale-v1/lane$gpu
while [[ ! -f "$prev.finished" ]];do
  pause_if_needed
  if grep -qE '^(incomplete|blocked|paused)$' "$prev.state";then mark "lane$gpu" blocked; exit 4;fi
  sleep 30
done
exec 8>>"logs/scale-$gpu.lock"
exec 9>>"logs/atlas-$gpu.lock"
exec 10>>"logs/refine-$gpu.lock"
if [[ $(cat "$prev.state") != complete ]] || ! flock -w 120 8 || ! flock -w 120 9 || ! flock -w 120 10;then
  mark "lane$gpu" blocked;exit 3
fi
task=land
if [[ $gpu == 1 ]];then task=change;fi
launch(){
  local module=$1 name=$2 phase=$3
  local marker="$root/$name.$phase.done"
  if [[ -e "$marker" ]];then return 0;fi
  check_free
  mark "lane$gpu" running
  mark "$name" "$phase"
  echo "$(date -u) GPU $gpu $name $phase"
  if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
       python -u -m "scripts.$module" "$name" "$phase" >> "logs/transfer-$name-$phase.log" 2>&1 </dev/null;then
    mark "$name" "failed-$phase";mark "lane$gpu" incomplete;exit 1
  fi
  touch "$marker"
}
for phase in train validate export;do launch map_specialist "$task" "$phase";done
mark "$task" complete
# Prefer runnable independent controls if a teacher is still training on the other GPU.
until_date=$(TZ=Asia/Shanghai date -d '2026-12-28 08:00' +%s)
while true;do
  remaining=0
  started=0
  for name in "${jobs[@]}";do
    if [[ -f "$root/$name.legacy.done" ]];then mark "$name" complete;continue;fi
    if [[ ! -f "$root/$name.plan.json" && $(date +%s) -ge "$until_date" ]];then
      mark "$name" deferred
      continue
    fi
    remaining=1
    ready=1
    case "${name:2}" in
      land) test -e "$maps/land/export.json" || ready=0 ;;
      change) test -e "$maps/change/export.json" || ready=0 ;;
      sam) test -e "$maps/teacher/checked.json" || ready=0 ;;
      vision) ;;
      *) [[ -s "$maps/land/export.json" && -s "$maps/change/export.json" ]] || ready=0
         if [[ "$name" == *_all || "$name" == *_edge_kd ]];then test -s "$maps/teacher/checked.json" || ready=0;fi ;;
    esac
    if [[ $ready == 0 ]];then mark "$name" waiting;continue;fi
    for phase in train segment change legacy;do launch map_joint "$name" "$phase";done
    mark "$name" complete
    echo "$(date -u) completed $name"
    started=1
    break
  done
  if [[ $remaining == 0 ]];then break;fi
  if [[ $started == 0 ]];then pause_if_needed;mark "lane$gpu" waiting;sleep 45;fi
done
if grep -qs '^deferred$' "$root"/"${jobs[0]:0:2}"*.state;then mark "lane$gpu" cutoff
else mark "lane$gpu" complete;fi
touch "$root/lane$gpu.finished"
