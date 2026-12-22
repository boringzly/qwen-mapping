#!/usr/bin/env bash
# Launch from the project root. Keep both lanes independent from the old paused study.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
case "$gpu" in 0) arm=control ;; 1) arm=local ;; *) exit 2 ;; esac
mode=${2:-pilot}
case "$mode" in pilot|full) ;; *) exit 2 ;; esac
root=work/runs/coverage-v1
exec 9>"logs/refine-$gpu.lock"
flock -n 9 || exit 3
test -f "$root/audit.json"
mark() {
  printf '%s\n' "$2" > "$root/$1.state.tmp"
  mv "$root/$1.state.tmp" "$root/$1.state"
}
phase() {
  local name=$1 part=$2
  if [[ -f "$root/$name.$part.done" ]]; then return; fi
  if [[ -f "$root/stop" ]]; then mark "$name" paused; exit 75; fi
  mark "$name" "$part"
  echo "$(date -u) $name $part"
  if ! tools/container env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
       python -u -m scripts.coverage "$name" "$part" \
       >> "logs/coverage-$name-$part.log" 2>&1 </dev/null; then
    mark "$name" "failed-$part"
    echo "$(date -u) failed $name $part"
    exit 1
  fi
  touch "$root/$name.$part.done"
}
if [[ "$mode" == pilot ]]; then
  for part in train panel; do phase "pilot_$arm" "$part"; done
  mark "pilot_$arm" complete
else
  [[ -f "$root/pilot_local.panel.done" && -f "$root/pilot_control.panel.done" ]] || exit 4
  for part in train segment change legacy; do phase "$arm" "$part"; done
  mark "$arm" complete
fi
echo "$(date -u) $mode $arm complete"
