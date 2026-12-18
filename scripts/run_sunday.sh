#!/usr/bin/env bash
# Follow an existing weekend lane. All dates below are local to the workstation.
set -euo pipefail
umask 077
root=work/runs/weekend-v1
log=logs/sunday
# A last started phase must be allowed to finish its paired evaluations.
end=${SUNDAY_END:-2026-12-20}
cutoff() {
  local clock
  case "$1" in
    11068) clock=20:00 ;;
    5534) clock=21:30 ;;
    2767) clock=23:00 ;;
    *) return 2 ;;
  esac
  date -d "${end}T${clock}:00+08:00" +%s
}
mark() {
  printf '%s\n' "$2" >"$root/$1.state.$$.tmp"
  mv "$root/$1.state.$$.tmp" "$root/$1.state"
}
wait_card() {
  local free jobs
  for _ in {1..240}; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    if [[ -z $jobs && $free =~ ^[0-9]+$ ]] && ((free>=23000)); then return 0; fi
    sleep 30
  done
  return 1
}
if [[ ${1:-status} == status ]]; then
  date -u
  for i in 0 1; do
    [[ -s $root/sunday$i.queue ]] || continue
    echo "GPU $i"
    while read -r name steps spare; do
      state=unregistered
      if [[ -s $root/$name.state ]]; then state=$(cat "$root/$name.state"); fi
      echo "$name $steps $state"
    done <"$root/sunday$i.queue"
  done
  exit
fi
gpu=$1
[[ $gpu =~ ^[01]$ ]] || exit 2
queue="$root/sunday$gpu.queue"
[[ -s $root/sunday.json && -s $queue && $(wc -l <"$queue") == 13 ]] || exit 2
exec 8>"$log.$gpu.lock"
flock -n 8 || exit 3
if [[ -e $root/sunday$gpu.finished ]]; then echo "Lane $gpu already ended"; exit; fi
while read -r name steps spare; do
  [[ $name =~ ^[a-zA-Z0-9_]+$ && $spare =~ ^[01]$ ]] || exit 2
  cutoff "$steps" >/dev/null
  [[ -e $root/$name.state ]] || { if ((spare)); then mark "$name" standby; else mark "$name" queued; fi; }
done <"$queue"
echo "$(date -u) reserved lane $gpu, waiting on first-stage lock"
# Share the physical GPU lock with the first wave. An interrupted predecessor needs inspection.
exec 7>>"logs/weekend.$gpu.lock"
flock -w 205200 7 || exit 4
[[ -e $root/lane$gpu.finished ]] || { echo "Predecessor interrupted"; exit 4; }
echo "$(date -u) acquired GPU $gpu"
while read -r name steps spare; do
  [[ ! -e $root/$name.done ]] || continue
  latest=$(cutoff "$steps")
  if [[ ! -e $root/$name.plan.json ]] && (($(date +%s)>=latest)); then
    mark "$name" deferred
    continue
  fi
  failed=0
  for phase in train segment change legacy; do
    [[ ! -e $root/$name.$phase.done ]] || continue
    ok=0
    for attempt in 1 2; do
      wait_card || { echo "GPU unavailable, pausing"; exit 4; }
      if [[ $phase == train && ! -e $root/$name.plan.json ]] && (($(date +%s)>=latest)); then
        mark "$name" deferred
        failed=2
        break
      fi
      [[ $(df -Pk "$root" | awk 'END {print $4}') -ge 20971520 ]] || { echo "Insufficient space"; exit 5; }
      mark "$name" "$phase"
      echo "$(date -u) $name $phase attempt $attempt"
      if tools/container env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
          python -u -m scripts.weekend "$name" "$phase" </dev/null >>"$log.$name.$phase.log" 2>&1; then
        touch "$root/$name.$phase.done"
        ok=1
        break
      fi
      sleep 20
    done
    if ((failed==2)); then break; fi
    if ((!ok)); then
      mark "$name" "failed-$phase"
      echo "$(date -u) $name failed at $phase"
      failed=1
      break
    fi
  done
  if ((!failed)); then
    mark "$name" complete
    touch "$root/$name.done"
  fi
done <"$queue"
echo "$(date -u) lane $gpu finished"
touch "$root/sunday$gpu.finished"
