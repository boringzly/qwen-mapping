#!/usr/bin/env bash
# Handover at phase boundaries. Run from the training server project root.
set -euo pipefail
umask 077
mode=${1:?--arm or --resume}
[[ $mode == --arm || $mode == --resume ]] || exit 2
prev=work/runs/detail-v1
next=work/runs/rescue-v1
handoff=$next/priority.handoff
detail_runner=${DETAIL_CODE:-tools/detail-1224-03}/scripts/atlas_container.sh
rescue_runner=${RESCUE_CODE:-tools/rescue-1224-03}/scripts/atlas_container.sh
exec 7>>logs/rescue-priority.lock
flock -n 7 || exit 3

mark(){
  printf '%s\n' "$2" > "$1.tmp.$BASHPID"
  mv "$1.tmp.$BASHPID" "$1"
}
signature(){ stat -c '%d:%i:%s:%y' "$1"; }
owned(){
  [[ -f $handoff && ! -L $prev/stop && $prev/stop -ef $handoff &&
     $(signature "$handoff") == "$(cat "$handoff.id")" ]]
}
check_pause(){
  if [[ -e $next/stop || -e work/runs/atlas-v1/stop || -e work/runs/zoom-v1/stop ]] ||
     { [[ -e $prev/stop ]] && ! owned; } ||
     [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then
    return 75
  fi
}
# Have both immutable deployments validate their own saved plans and manifests.
plan(){
  local gpu head tail detail rescue
  for gpu in 0 1; do
    detail=$(bash "$detail_runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m scripts.detail lane "$gpu") || return 1
    rescue=$(bash "$rescue_runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m scripts.rescue lane "$gpu") || return 1
    if [[ $gpu == 0 ]]; then
      [[ $detail == 'tiles77 warp fusion77 temporal' && $rescue == 'proposal mining proposal_mining rescue77' ]] || return 1
      head=fusion77; tail=temporal
    else
      [[ $detail == 'fusion prompt hires spatial' && $rescue == 'rescue window proposal_window window_mining' ]] || return 1
      head=hires; tail=spatial
    fi
    printf '%s %s %s\n' "$head" "$rescue" "$tail"
  done
}
check_pause
order=$(plan)
mapfile -t lanes <<< "$order"
[[ ${#lanes[@]} == 2 ]]
if [[ $mode == --arm ]]; then
  [[ ! -e $prev/stop && ! -e $handoff && ! -e $next/priority.plan ]]
  for name in tiles77 warp fusion prompt; do
    [[ $(cat "$prev/$name.state") == complete && -f $prev/$name.legacy.done ]]
  done
  for gpu in 0 1; do
    [[ $(cat "$next/lane$gpu.state") == waiting && $(cat "$prev/lane$gpu.state") == running ]]
    for lock in rescue detail atlas refine; do
      if flock -n "logs/$lock-$gpu.lock" true; then echo "Missing $lock lock on GPU $gpu"; exit 4; fi
    done
    read -ra jobs <<< "${lanes[gpu]}"
    [[ ! -e "$prev/${jobs[5]}.state" && ! -e "$prev/${jobs[5]}" ]]
    for name in "${jobs[@]:1:4}"; do
      [[ ! -e $next/$name.state && ! -e $next/$name ]]
    done
  done
  [[ $(cat "$prev/hires.state") == legacy && $(cat "$prev/fusion77.state") == change ]]
  check_pause
  mark "$next/priority.plan" "$order"
  mark "$handoff" "Automatic phase handover. Use rescue-v1/stop for an operator pause."
  mark "$handoff.id" "$(signature "$handoff")"
  ln -T "$handoff" "$prev/stop"
else
  [[ $(cat "$next/priority.plan") == "$order" ]]
fi
echo "$(date -u) $mode"
printf '%s\n' "$order"

run_job(){
  local study=$1 name=$2 root runner phase used
  root=work/runs/$study-v1
  runner=$detail_runner
  if [[ $study == rescue ]]; then runner=$rescue_runner; fi
  for phase in train segment change legacy; do
    if [[ -f $root/$name.$phase.done ]]; then continue; fi
    if ! check_pause; then mark "$root/lane$gpu.state" paused; exit 75; fi
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ ! $used =~ ^[0-9]+$ || $used -ge 500 ]]; then mark "$root/lane$gpu.state" blocked; exit 3; fi
    mark "$root/lane$gpu.state" running
    mark "$root/$name.state" "$phase"
    echo "$(date -u) GPU $gpu $study $name $phase"
    if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
      python -u -m "scripts.$study" "$name" "$phase" >>"logs/$study-$name-$phase.log" 2>&1 </dev/null; then
      mark "$root/$name.state" "failed-$phase"
      mark "$root/lane$gpu.state" incomplete
      exit 1
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$root/$name.state" complete
}

lane(){
  local gpu=$1 head tail name phase
  local -a jobs
  read -ra jobs <<< "${lanes[gpu]}"
  head=${jobs[0]}; tail=${jobs[5]}
  exec 5>>"logs/rescue-$gpu.lock"
  flock -w 180 5
  if [[ ! -f $next/lane$gpu.finished ]]; then mark "$next/lane$gpu.state" waiting; fi
  echo "$(date -u) waiting for $head"
  exec 6>>"logs/detail-$gpu.lock"
  flock -w 14400 6
  exec 8>>"logs/atlas-$gpu.lock"
  exec 9>>"logs/refine-$gpu.lock"
  flock -w 120 8
  flock -w 120 9
  # Never replace an incomplete in-flight phase's success marker.
  for phase in train segment change; do
    [[ -f $prev/$head.$phase.done ]] || { mark "$next/lane$gpu.state" blocked; exit 4; }
  done
  if [[ $head == hires && ! -f $prev/hires.legacy.done ]]; then mark "$next/lane$gpu.state" blocked; exit 4; fi
  (
    flock 4
    touch "$next/priority$gpu.claimed"
    if [[ -e $next/priority0.claimed && -e $next/priority1.claimed ]] && owned; then
      unlink "$prev/stop"
    fi
  ) 4>>logs/rescue-transfer.lock
  echo "$(date -u) GPU $gpu acquired"
  if [[ ! -e $prev/$tail.state ]]; then mark "$prev/$tail.state" deferred; fi
  run_job detail "$head"
  if [[ ! -f $prev/lane$gpu.finished ]]; then mark "$prev/lane$gpu.state" waiting; fi
  for name in "${jobs[@]:1:4}"; do run_job rescue "$name"; done
  mark "$next/lane$gpu.state" complete
  run_job detail "$tail"
  mark "$prev/lane$gpu.state" complete
  touch "$prev/lane$gpu.finished"
  echo "$(date -u) GPU $gpu completed"
}
lane 0 >>logs/rescue-priority-lane0.log 2>&1 &
p0=$!
lane 1 >>logs/rescue-priority-lane1.log 2>&1 &
p1=$!
result=0
wait "$p0" || result=$?
wait "$p1" || result=$?
if [[ $result != 0 ]]; then echo "Inspect priority lanes ($result)"; exit "$result"; fi
# The rescue monitor embeds detail's live report. Keep it refreshing through
# the deferred jobs, including their last validation and gallery update.
for ((i=0; i<240; ++i)); do
  if [[ -s $prev/RESULTS.md ]] && grep -q '"detail": {"done": true, "rows": {"fusion":' "$prev/index.html"; then
    touch "$next/lane0.finished" "$next/lane1.finished"
    echo "$(date -u) both lanes and detail report complete"
    exit 0
  fi
  sleep 15
done
echo "Inspect detail report before closing the combined queue"
exit 4
