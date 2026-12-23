#!/usr/bin/env bash
# From the server root: --arm during both/guard, or --resume after an inspection.
# Acquire the original per-device locks. Never signal a trainer or synthesize a
# phase marker for an older process. The plan is emitted by the tested image.
set -euo pipefail
umask 077
mode=${1:?--arm or --resume}
case "$mode" in --arm|--resume) ;; *) exit 2 ;; esac
runner="$(dirname "$0")/atlas_container.sh"
prev=work/runs/zoom-v1
next=work/runs/atlas-v1
handoff=$next/priority.handoff
exec 7>logs/priority.lock
flock -n 7 || exit 3
test -s "$next/ready.json" && test -s "$prev/data.ready" || exit 4
test ! -e "$next/stop"
plan=$(bash "$runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  python -m scripts.atlas priority-plan)
mapfile -t lanes <<< "$plan"
[[ ${#lanes[@]} == 2 && ${lanes[0]} == 'zoom:both '* && ${lanes[1]} == 'zoom:guard '* ]]
mark() {
  printf '%s\n' "$2" > "$1.tmp.$BASHPID"
  mv "$1.tmp.$BASHPID" "$1"
}
signature() { stat -c '%d:%i:%s:%y' "$1"; }
owned() {
  [[ -f "$handoff" && "$prev/stop" -ef "$handoff" &&
     $(signature "$handoff") == "$(cat "$handoff.id")" ]]
}
if [[ $mode == --arm ]]; then
  test ! -e "$prev/stop"
  test ! -e "$next/priority.plan"
  for n in control77 local77 replay fresh land change; do
    [[ $(cat "$prev/$n.state") == complete && -f "$prev/$n.legacy.done" ]]
  done
  for n in both guard; do
    [[ $(cat "$prev/$n.state") == train && ! -f "$prev/$n.train.done" ]]
  done
  for gpu in 0 1; do
    [[ $(cat "$next/lane$gpu.state") == waiting ]]
    if flock -n "logs/refine-$gpu.lock" true; then echo "No active lane $gpu"; exit 4; fi
  done
  mark "$next/priority.plan" "$plan"
  mark "$handoff" "Automatic handover at the next phase boundary. Use atlas-v1/stop to pause."
  mark "$handoff.id" "$(signature "$handoff")"
  # An exclusive hard link cannot overwrite an operator's existing stop request.
  ln "$handoff" "$prev/stop"
else
  [[ "$(cat "$next/priority.plan")" == "$plan" ]]
  if [[ -e "$prev/stop" ]]; then owned || exit 75; fi
fi
echo "$(date -u) $mode"
printf '%s\n' "$plan"

lane() {
  local gpu=$1 job study name phase root lane_state gpu_state
  local -a jobs cmd
  read -ra jobs <<< "${lanes[gpu]}"
  lane_state="$next/lane$gpu.state"
  gpu_state="$next/handoff$gpu"
  mark "$gpu_state.waiting" waiting
  # The original queue finishes its in-flight phase and writes its own .done
  # before yielding. The faster GPU can enter validation immediately.
  exec 8>"logs/atlas-$gpu.lock"
  flock -w 300 8
  exec 9>"logs/refine-$gpu.lock"
  flock -w 14400 9
  mv "$gpu_state.waiting" "$gpu_state.claimed"
  (
    flock 6
    if [[ -e $next/handoff0.claimed && -e $next/handoff1.claimed ]] && owned; then
      unlink "$prev/stop"
      echo "$(date -u) both lanes acquired, handover cleared"
    fi
  ) 6>logs/priority-transfer.lock
  echo "$(date -u) GPU $gpu acquired"
  mark "$lane_state" running
  for job in "${jobs[@]}"; do
    study=${job%:*}
    name=${job#*:}
    case "$study" in
      zoom) root=$prev; cmd=(tools/container) ;;
      atlas) root=$next; cmd=(bash "$runner") ;;
      *) exit 4 ;;
    esac
    cmd+=(env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m "scripts.$study")
    if [[ $study == atlas ]]; then cmd+=(priority); fi
    # A failed original trainer needs inspection, not an automatic restart.
    if [[ $name == both || $name == guard ]]; then
      if [[ ! -f "$root/$name.train.done" ]]; then mark "$lane_state" blocked; exit 5; fi
    fi
    for phase in train segment change legacy; do
      if [[ -f "$root/$name.$phase.done" ]]; then continue; fi
      if [[ -e "$next/stop" ]] || { ! owned && [[ -e "$prev/stop" ]]; } ||
          [[ $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then
        mark "$root/$name.state" paused
        mark "$lane_state" paused
        exit 75
      fi
      mark "$root/$name.state" "$phase"
      echo "$(date -u) GPU $gpu $job $phase"
      if ! "${cmd[@]}" "$name" "$phase" >>"logs/$study-$name-$phase.log" 2>&1 </dev/null; then
        mark "$root/$name.state" "failed-$phase"
        mark "$lane_state" incomplete
        echo "$(date -u) failed GPU $gpu $job $phase"
        exit 1
      fi
      touch "$root/$name.$phase.done"
    done
    mark "$root/$name.state" complete
    echo "$(date -u) completed $job"
  done
  mark "$lane_state" complete
  touch "$prev/lane$gpu.finished" "$next/lane$gpu.finished"
}
lane 0 >>logs/priority-lane0.log 2>&1 &
p0=$!
lane 1 >>logs/priority-lane1.log 2>&1 &
p1=$!
result=0
wait "$p0" || result=$?
wait "$p1" || result=$?
echo "$(date -u) priority lanes ended ($result)"
exit "$result"
