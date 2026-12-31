#!/usr/bin/env bash
# Launch once per physical card. Jobs have a common, already verified parent.
set -euo pipefail
umask 077
gpu=${1:?Missing GPU}
pin=${2:?Missing verified holiday plan digest}
case "$gpu" in
  0) mode=onepass;;
  1) mode=categorical;;
  *) exit 2;;
esac
root=work/runs/holiday-v1
prev=work/runs/carto-v1
lane=lane$gpu
id=holiday159
runner="$(dirname "$0")/atlas_container.sh"
echo "$pin  $root/ready.json" | sha256sum -c -
echo "545ee9474e32f10a741b2fb0704d1c683550331d4d6ed5e689fb217dd28f5014  $prev/ready.json" | sha256sum -c -
exec 5>>"logs/$id-$gpu.lock"
flock -n 5 || exit 3
mark(){
    printf '%s\n' "$2" > "$root/$1.state.tmp.$$"
    mv "$root/$1.state.tmp.$$" "$root/$1.state"
}
guard(){
    for study in holiday carto raster flow generation joint geo ablation refinement evidence land-transfer transfer maps scale query cascade balance rescue detail atlas zoom; do
        if [[ -e work/runs/$study-v1/stop ]];then mark "$lane" paused;exit 75;fi
    done
    if [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 83886080 ]];then mark "$lane" paused;exit 75;fi
}
run(){
    local devices=$1
    shift
    bash "$runner" env CUDA_VISIBLE_DEVICES="$devices" QRS_LABEL_STUDY=holiday QRS_REFINEMENT=ablation \
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m "$@" </dev/null
}
if [[ -e "$root/$lane.finished" ]];then grep -qx complete "$root/$lane.state";exit;fi
mark "$lane" waiting
while [[ ! -f "$prev/$lane.finished" ]];do
    guard
    # A failed experiment cannot change the frozen parent of these new runs.
    # Only proceed after all preceding controllers have relinquished this GPU.
    if grep -Eq '^(blocked|failed)$' "$prev/$lane.state";then
        echo "$(date -u) Upstream incomplete, independent continuation after lock and parent checks"
        break
    fi
    sleep 30
done
for up in carto158 raster157 flow156 gen155 joint154 geo ablation refinement evidence atlas scale transfer land-transfer refine;do
    exec {fd}>>"logs/$up-$gpu.lock"
    until flock -w 60 "$fd";do guard;done
done
guard
mark "$lane" preflight
if ! run "" scripts.generation_audit preflight expanded >"logs/$id-$gpu-preflight.log" 2>&1;then
    mark "$lane" blocked;exit 3
fi
queue=$(run "" scripts.generation_job lane "$gpu")
[[ "$queue" =~ ^[a-z_]+(\ [a-z_]+){7}$ ]] || { mark "$lane" blocked;exit 3; }
failed=0
consecutive=0
for name in $queue;do
    [[ $name == *_"$mode" ]] || { mark "$lane" blocked;exit 3; }
    if [[ -s "$root/$name.verified.json" ]];then continue;fi
    if (( consecutive >= 2 ));then mark "$lane" blocked;exit 3;fi
    mark "$lane" "$name"
    for phase in train segment change legacy;do
        if [[ -e "$root/$name.$phase.done" ]];then continue;fi
        while true;do
            guard
            used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits || true)
            if [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]];then break;fi
            mark "$name" waiting
            sleep 30
        done
        mark "$name" "$phase"
        echo "$(date -u) GPU $gpu $name $phase"
        log="logs/$id-$name-$phase.log"
        if ! run "$gpu" scripts.generation_job "$name" "$phase" >>"$log" 2>&1;then
            # The existing trainer verifies the plan, resume tensors and RNG before continuing.
            if [[ "$phase" == train && ! -e "$root/$name/final/rs.json" ]] &&
              compgen -G "$root/$name/checkpoint-*/optimizer.pt" >/dev/null;then
                sleep 30
                guard
                used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits || true)
                if [[ "$used" =~ ^[0-9]+$ && "$used" -lt 500 ]] &&
                  run "$gpu" scripts.generation_job "$name" train >>"$log" 2>&1;then
                    touch "$root/$name.train.done"
                    continue
                fi
            fi
            mark "$name" failed-"$phase";failed=1;consecutive=$((consecutive+1));continue 2
        fi
        touch "$root/$name.$phase.done"
    done
    mark "$name" complete
    for action in score check;do
        guard
        if ! run "" scripts.generation_audit "$action" "$name" >>"logs/$id-$name-score.log" 2>&1;then
            mark "$name" failed-score;failed=1;consecutive=$((consecutive+1));continue 2
        fi
    done
    consecutive=0
    run "" scripts.generation_audit contrasts >>"logs/$id-$gpu-pairs.log" 2>&1 || echo 'Retry contrasts after next run'
done
run "" scripts.generation_audit contrasts >>"logs/$id-$gpu-pairs.log" 2>&1 || failed=1
if ((failed));then mark "$lane" incomplete;exit 1;fi
mark "$lane" complete
touch "$root/$lane.finished"
