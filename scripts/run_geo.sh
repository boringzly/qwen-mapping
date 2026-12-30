#!/usr/bin/env bash
# One matched experiment per card. Never preempt a previous run or restart a completed phase.
set -euo pipefail
umask 077
gpu=${1:?lane}
case "$gpu" in
  0) name=map_4ep;;
  1) name=geo_4ep;;
  *) exit 2;;
esac
root=work/runs/geo-v1
prev=work/runs/ablation-v1
prior=map_3ep
label=geo
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 5>>"logs/$label-$gpu.lock"
flock -n 5 || exit 3
test ! -e "$root/lane$gpu.finished" || exit 0
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
guard(){
  for step in "$label" ablation refinement evidence land-transfer transfer maps scale query cascade balance rescue detail atlas zoom; do
    if [[ -e work/runs/$step-v1/stop ]];then mark "lane$gpu" paused;exit 75;fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "lane$gpu" paused;exit 75;fi
}
blocked(){ mark "lane$gpu" blocked;exit 3; }
mark "lane$gpu" waiting
test -e "$prev/lane0.finished" && test -e "$prev/lane1.finished" || blocked
exec 13>>"logs/refinement-$gpu.lock"
exec 14>>"logs/ablation-$gpu.lock"
flock -w 120 13 || blocked
flock -w 120 14 || blocked
exec 11>>"logs/evidence-$gpu.lock"
flock -w 120 11 || blocked
exec 6>>"logs/land-transfer-$gpu.lock"
exec 7>>"logs/transfer-$gpu.lock"
exec 8>>"logs/scale-$gpu.lock"
exec 9>>"logs/atlas-$gpu.lock"
exec 10>>"logs/refine-$gpu.lock"
for fd in 6 7 8 9 10;do flock -w 120 "$fd" || blocked;done
grep -qx complete "$prev/$prior.state" || blocked
for phase in train segment change legacy;do
  test -f "$prev/$prior.$phase.done" || blocked
  if [[ -e "$root/$name.$phase.done" ]];then continue;fi
  guard
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]] || blocked
  mark "lane$gpu" running
  mark "$name" "$phase"
  echo "$(date -u) GPU $gpu $name $phase"
  if ! bash "$runner" env QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
       python -u -m scripts.geo_job "$name" "$phase" >> "logs/geo-$name-$phase.log" 2>&1 </dev/null;then
    mark "$name" "failed-$phase";mark "lane$gpu" incomplete;exit 1
  fi
  touch "$root/$name.$phase.done"
done
mark "$name" complete
mark "lane$gpu" scoring
for action in score check;do
  if ! bash "$runner" env QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
       python -u -m scripts.geo_audit "$action" "$name" >> "logs/geo-$name-score.log" 2>&1 </dev/null;then
    mark "lane$gpu" failed-score;exit 1
  fi
done
mark "lane$gpu" complete
touch "$root/lane$gpu.finished"
exec 12>>"$root/paired.lock"
flock 12
if [[ -e "$root/lane0.finished" && -e "$root/lane1.finished" && ! -e "$root/paired.verified.json" ]];then
  for action in score check;do
    bash "$runner" env QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
      python -u -m scripts.geo_audit "$action" paired >> "logs/$label-paired.log" 2>&1
  done
fi
