#!/usr/bin/env bash
# Run from the host project directory. "pilot" trains only controls while checking the new branch.
set -euo pipefail
umask 077
gpu=${1:?GPU 0 or 1}
case "$gpu" in 0) p=joint4 ;; 1) p=small4 ;; *) exit 2 ;; esac
root=work/runs/refine-v1
mkdir -p "$root" logs
if [[ -e "$root/pause-full" ]]; then
  echo "Paused by request. Check the training cutoff before resuming."
  exit 75
fi
mode=${2:-all}
if [[ $mode == sides ]]; then
  # Wait behind the original lane, including its verification steps.
  exec 8>"logs/refine-sides-$gpu.lock"
  flock -n 8 || exit 3
  touch "$root/sides$gpu.queued"
elif [[ $mode != pilot && $mode != all ]]; then
  exit 2
fi
exec 9>"logs/refine-$gpu.lock"
if [[ $mode == sides ]]; then
  flock -w 28800 9 || exit 4
  [[ -f "$root/lane$gpu.finished" ]] || exit 5
else
  flock -n 9 || exit 3
fi

mark() {
  printf '%s\n' "$2" >"$root/$1.state.tmp"
  mv "$root/$1.state.tmp" "$root/$1.state"
}

phase() {
  local name=$1 part=$2
  local donefile="$root/$name.$part.done"
  if [[ -f $donefile ]]; then return; fi
  mark "$name" "$part"
  echo "$(date -u) $name $part"
  if ! tools/container env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
       python -u -m scripts.refine "$name" "$part" >>"logs/refine-$name-$part.log" 2>&1 </dev/null; then
    mark "$name" "failed-$part"
    echo "$(date -u) failed $name $part"
    exit 1
  fi
  touch "$donefile"
}

if [[ $mode == sides ]]; then
  for part in train segment change legacy; do
    phase "$p-sides" "$part"
  done
  mark "$p-sides" complete
  touch "$root/sides$gpu.finished"
  echo "$(date -u) sides complete"
  exit 0
fi

phase "$p-pilot_control" train
if [[ $mode == pilot ]]; then exit 0; fi
phase "$p" panel
phase "$p-pilot_control" panel
mark "$p-pilot_control" complete
phase "$p-pilot_refined" train
phase "$p-pilot_refined" panel
mark "$p-pilot_refined" complete
for arm in refined control loss; do
  for part in train segment change legacy; do
    phase "$p-$arm" "$part"
  done
  mark "$p-$arm" complete
done
touch "$root/lane$gpu.finished"
echo "$(date -u) complete"
