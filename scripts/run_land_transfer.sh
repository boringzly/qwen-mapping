#!/usr/bin/env bash
# Wait without reserving a GPU. Acquire the existing locks only after the preceding lane exits.
set -euo pipefail
umask 077
gpu=${1:?lane}
[[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
root=work/runs/land-transfer-v1
prev=work/runs/transfer-v1
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 6>>"logs/land-transfer-$gpu.lock"
flock -n 6 || exit 3
test ! -e "$root/lane$gpu.finished" || exit 0
end=$(TZ=Asia/Shanghai date -d '2026-12-28 08:00' +%s)
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
guard(){
  for step in land-transfer transfer maps scale query cascade balance rescue detail atlas zoom;do
    if [[ -e work/runs/$step-v1/stop ]];then mark "lane$gpu" paused;exit 75;fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "lane$gpu" paused;exit 75;fi
}
cutoff(){
  mark "lane$gpu" cutoff
  touch "$root/lane$gpu.finished"
  exit 0
}
guard
plan=$(bash "$runner" env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python -m scripts.land_transfer lane "$gpu")
read -ra jobs <<< "$plan"
[[ ${#jobs[@]} == 2 ]]
mark "lane$gpu" waiting
while [[ ! -f "$prev/lane$gpu.finished" ]];do
  guard
  if [[ $(date +%s) -ge $end ]];then cutoff;fi
  if grep -qE '^(incomplete|blocked|paused)$' "$prev/lane$gpu.state";then mark "lane$gpu" blocked;exit 4;fi
  sleep 60
done
if grep -qx cutoff "$prev/lane$gpu.state";then cutoff;fi
exec 7>>"logs/transfer-$gpu.lock"
exec 8>>"logs/scale-$gpu.lock"
exec 9>>"logs/atlas-$gpu.lock"
exec 10>>"logs/refine-$gpu.lock"
if ! grep -qx complete "$prev/lane$gpu.state" || ! flock -w 120 7 || ! flock -w 120 8 || ! flock -w 120 9 || ! flock -w 120 10;then
  mark "lane$gpu" blocked;exit 3
fi
for name in "${jobs[@]}";do
  for phase in train segment change legacy;do
    if [[ -e "$root/$name.$phase.done" ]];then continue;fi
    guard
    if [[ ! -f "$root/$name.plan.json" && $(date +%s) -ge $end ]];then cutoff;fi
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ ! "$used" =~ ^[0-9]+$ || "$used" -ge 500 ]];then mark "lane$gpu" blocked;exit 3;fi
    mark "lane$gpu" running
    mark "$name" "$phase"
    echo "$(date -u) GPU $gpu $name $phase"
    if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
         python -u -m scripts.land_transfer "$name" "$phase" >> "logs/land-transfer-$name-$phase.log" 2>&1 </dev/null;then
      mark "$name" "failed-$phase";mark "lane$gpu" incomplete;exit 1
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
done
mark "lane$gpu" complete
touch "$root/lane$gpu.finished"
