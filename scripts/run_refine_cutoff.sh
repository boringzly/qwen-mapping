#!/usr/bin/env bash
# Drain the running control, defer long jobs and fill only complete short comparisons.
set -euo pipefail
umask 077
gpu=${1:?GPU 0 or 1}
case "$gpu" in 0) p=joint4 ;; 1) p=small4 ;; *) exit 2 ;; esac
root=work/runs/refine-v1
cutoff=$(cat "$root/pause-full")
[[ $cutoff =~ ^[0-9]+$ ]] || exit 2
exec 8>"logs/refine-cutoff-$gpu.lock"
flock -n 8 || exit 3
touch "$root/cutoff$gpu.queued"
exec 9>"logs/refine-$gpu.lock"
left=$((cutoff-$(date +%s)-180))
((left>0)) && flock -w "$left" 9 || exit 4
[[ -e "$root/$p-control.legacy.done" && -e "$root/$p-loss.paused" ]] || exit 5
[[ ! -e "$root/$p-loss.plan.json" && ! -e "$root/$p-sides.plan.json" ]] || exit 6
echo paused >"$root/$p-loss.state"
echo paused >"$root/$p-sides.state"
for arm in loss sides; do
  name="$p-pilot_$arm"
  if [[ -f "$root/$name.panel.done" ]]; then continue; fi
  if (( cutoff-$(date +%s) < 660 )); then
    echo deferred >"$root/$name.state"
    continue
  fi
  for phase in train panel; do
    if [[ -f "$root/$name.$phase.done" ]]; then continue; fi
    left=$((cutoff-$(date +%s)-180))
    if ((left<1)); then echo deferred >"$root/$name.state"; break; fi
    echo "$phase" >"$root/$name.state"
    echo "$(date -u) $name $phase"
    if ! timeout -k 30 "$left" tools/container env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 \
       OPENBLAS_NUM_THREADS=1 python -u -m scripts.refine "$name" "$phase" \
       >>"logs/refine-$name-$phase.log" 2>&1 </dev/null; then
      echo "failed-$phase" >"$root/$name.state"
      exit 7
    fi
    touch "$root/$name.$phase.done"
  done
  if [[ -f "$root/$name.panel.done" ]]; then echo complete >"$root/$name.state"; fi
done
touch "$root/cutoff$gpu.finished"
echo "$(date -u) cutoff complete, GPU $gpu released"
