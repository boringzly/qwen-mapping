#!/usr/bin/env bash
# One isolated lane follows its matching, completed 4B map run.
set -euo pipefail
umask 077
gpu=${1:?GPU required}
case "$gpu" in 0) name=onepass;; 1) name=categorical;; *) exit 2;; esac
lane=lane$gpu
root=work/runs/carto-v1
prev=work/runs/raster-v1
runner="$(dirname "$0")/atlas_container.sh"
test -s "$root/ready.json"
exec 5>>"logs/carto158-$gpu.lock"
flock -n 5 || exit 3
mark(){
    printf '%s\n' "$1" > "$root/$lane.state.tmp.$$"
    mv "$root/$lane.state.tmp.$$" "$root/$lane.state"
}
blocked(){ mark blocked;exit 3; }
guard(){
    for s in carto raster flow generation joint geo ablation refinement evidence land-transfer transfer maps scale query cascade balance rescue detail atlas zoom;do
        if [[ -e work/runs/$s-v1/stop ]];then mark paused; exit 75;fi
    done
    if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark paused;exit 75;fi
}
if [[ -f "$root/$lane.finished" ]];then test -s "$root/$name/verified.json";exit;fi
mark waiting
while [[ ! -f "$prev/$lane.finished" ]];do
    guard
    if grep -Eq '^(incomplete|blocked|paused)$' "$prev/$lane.state";then blocked;fi
    sleep 30
done
for upstream in raster157 flow156 gen155 joint154 geo ablation refinement evidence atlas scale transfer land-transfer refine;do
    exec {fd}>>"logs/$upstream-$gpu.lock"
    flock -w 300 "$fd" || blocked
done
grep -qx complete "$prev/$lane.state" || blocked
grep -qx complete "$prev/$name.state" || blocked
for phase in train segment change legacy;do test -f "$prev/$name.$phase.done" || blocked;done
test -s "$prev/$name.verified.json" || blocked
for attempt in {1..20};do
    guard
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]];then break;fi
    if ((attempt==20));then blocked;fi
    sleep 15
done
mark running
if ! bash "$runner" env QRS_LABEL_STUDY=raster QRS_REFINEMENT=ablation CUDA_VISIBLE_DEVICES="$gpu" \
     OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m scripts.carto_job "$name" </dev/null;then
    if [[ -f "$root/stop" ]];then mark paused;else mark failed;fi
    exit 1
fi
test -s "$root/$name/verified.json" || blocked
mark complete
touch "$root/$lane.finished"
