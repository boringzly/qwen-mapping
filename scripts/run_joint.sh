#!/usr/bin/env bash
# Start independently of the workstation. Do not touch either active geo-v1 job.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
case "$gpu" in
  0) queue=(sat expanded words semantic freq);;
  1) queue=(both replay video ssl satfreq);;
  *) exit 2;;
esac
root=work/runs/joint-v1
prev=work/runs/geo-v1
lane=lane$gpu
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 5>>"logs/joint154-$gpu.lock"
flock -n 5 || exit 3
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
guard(){
  for step in joint geo ablation refinement evidence land-transfer transfer maps scale query cascade balance rescue detail atlas zoom;do
    if [[ -e work/runs/$step-v1/stop ]];then mark "$lane" paused;exit 75;fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "$lane" paused;exit 75;fi
}
blocked(){ mark "$lane" blocked;exit 3; }
cpu(){
  bash "$runner" env CUDA_VISIBLE_DEVICES= QRS_REFINEMENT=ablation OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python -u -m scripts.joint_audit "$@" </dev/null
}
mark "$lane" waiting
while [[ ! -s "$prev/paired.verified.json" ]];do
  guard
  sleep 45
done
exec 6>>"logs/geo-$gpu.lock"
exec 7>>"logs/ablation-$gpu.lock"
exec 8>>"logs/refinement-$gpu.lock"
exec 9>>"logs/evidence-$gpu.lock"
exec 10>>"logs/atlas-$gpu.lock"
exec 11>>"logs/scale-$gpu.lock"
exec 12>>"logs/transfer-$gpu.lock"
exec 13>>"logs/land-transfer-$gpu.lock"
exec 14>>"logs/refine-$gpu.lock"
for fd in 6 7 8 9 10 11 12 13 14;do flock -w 300 "$fd" || blocked;done
for k in 0 1;do test -e "$prev/lane$k.finished" || blocked;done
for name in map_4ep geo_4ep;do
  grep -qx complete "$prev/$name.state" || blocked
  for p in train segment change legacy;do test -f "$prev/$name.$p.done" || blocked;done
done
failed=0
for name in "${queue[@]}";do
  if [[ -s "$root/$name.verified.json" ]];then continue;fi
  mark "$lane" "$name"
  for phase in train segment change legacy;do
    test ! -e "$root/$name.$phase.done" || continue
    guard
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]] || blocked
    mark "$name" "$phase"
    echo "$(date -u) GPU $gpu $name $phase"
    if ! bash "$runner" env QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
         python -u -m scripts.joint_job "$name" "$phase" >> "logs/joint154-$name-$phase.log" 2>&1 </dev/null;then
      mark "$name" "failed-$phase";failed=1;continue 2
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
  for action in score check;do
    if ! cpu "$action" "$name" >> "logs/joint154-$name-score.log" 2>&1;then
      mark "$name" failed-score;failed=1;continue 2
    fi
  done
  cpu contrasts >>"logs/joint154-$gpu-paired.log" 2>&1 || echo "Retry comparison after the next job"
done
cpu contrasts >>"logs/joint154-$gpu-paired.log" 2>&1 || failed=1
if ((failed));then mark "$lane" incomplete;exit 1;fi
mark "$lane" complete
touch "$root/$lane.finished"
