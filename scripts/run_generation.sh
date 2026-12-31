#!/usr/bin/env bash
# Start from the server project root, one controller per GPU. No parent job is signalled.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
case "$gpu" in
  0) queue=(continued draw thaw native); prior=(sat expanded words semantic freq);;
  1) queue=(combined direct deep mined); prior=(both replay video ssl satfreq);;
  *) exit 2;;
esac
root=work/runs/generation-v1
prev=work/runs/joint-v1
lane=lane$gpu
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 5>>"logs/gen155-$gpu.lock"
flock -n 5 || exit 3
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
  mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
guard(){
  for s in generation joint geo ablation refinement evidence land-transfer transfer maps scale query cascade balance rescue detail atlas zoom;do
    if [[ -e work/runs/$s-v1/stop ]];then mark "$lane" paused;exit 75;fi
  done
  if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "$lane" paused;exit 75;fi
}
blocked(){ mark "$lane" blocked;exit 3; }
cpu(){
  bash "$runner" env CUDA_VISIBLE_DEVICES= QRS_REFINEMENT=ablation OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python -u -m scripts.generation_audit "$@" </dev/null
}
mark "$lane" waiting
while [[ ! -e "$prev/$lane.finished" ]];do
  guard
  if grep -Eq '^(incomplete|blocked|paused)$' "$prev/$lane.state";then blocked;fi
  sleep 30
done
# Wait only for this card's five verified jobs and release of all upstream locks.
exec 6>>"logs/joint154-$gpu.lock"
exec 7>>"logs/geo-$gpu.lock"
exec 8>>"logs/ablation-$gpu.lock"
exec 9>>"logs/refinement-$gpu.lock"
exec 10>>"logs/evidence-$gpu.lock"
exec 11>>"logs/atlas-$gpu.lock"
exec 12>>"logs/scale-$gpu.lock"
exec 13>>"logs/transfer-$gpu.lock"
exec 14>>"logs/land-transfer-$gpu.lock"
exec 15>>"logs/refine-$gpu.lock"
for fd in {6..15};do flock -w 300 "$fd" || blocked;done
grep -qx complete "$prev/$lane.state" || blocked
for name in "${prior[@]}";do
  grep -qx complete "$prev/$name.state" || blocked
  h=$(sha256sum "$prev/$name.audit.json"|cut -d' ' -f1)
  grep -Fq "\"sha\": \"$h\"" "$prev/$name.verified.json" || blocked
  for p in train segment change legacy;do test -f "$prev/$name.$p.done" || blocked;done
done
failed=0
for name in "${queue[@]}";do
  if [[ -s "$root/$name.verified.json" ]];then continue;fi
  mark "$lane" "$name"
  for phase in train segment change legacy;do
    test ! -e "$root/$name.$phase.done" || continue
    for attempt in {1..20};do
      guard
      used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
      if [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]];then break;fi
      if ((attempt==20));then blocked;fi
      sleep 15
    done
    mark "$name" "$phase"
    echo "$(date -u) GPU $gpu $name $phase"
    if ! bash "$runner" env QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
         python -u -m scripts.generation_job "$name" "$phase" >> "logs/gen155-$name-$phase.log" 2>&1 </dev/null;then
      mark "$name" "failed-$phase";failed=1;continue 2
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
  for action in score check;do
    if ! cpu "$action" "$name" >> "logs/gen155-$name-score.log" 2>&1;then
      mark "$name" failed-score;failed=1;continue 2
    fi
  done
  cpu contrasts >>"logs/gen155-$gpu-paired.log" 2>&1 || echo "Retry comparison after next arm"
done
cpu contrasts >>"logs/gen155-$gpu-paired.log" 2>&1 || failed=1
if ((failed));then mark "$lane" incomplete;exit 1;fi
mark "$lane" complete
touch "$root/$lane.finished"
