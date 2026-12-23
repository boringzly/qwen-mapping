#!/usr/bin/env bash
# Start these two independent lanes from the server project root. No GPU is reserved while waiting.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
case "$gpu" in
  0) jobs=(semantic edges semantic_edges semantic_tiles) ;;
  1) jobs=(decoder tiles joint joint77) ;;
  *) exit 2 ;;
esac
runner="$(dirname "$0")/atlas_container.sh"
root=work/runs/atlas-v1
prev=work/runs/zoom-v1
test -s "$root/ready.json"
exec 8>"logs/atlas-$gpu.lock"
flock -n 8 || exit 3
mark(){
  printf '%s\n' "$2" > "$root/$1.state.tmp"
  mv "$root/$1.state.tmp" "$root/$1.state"
}
echo "$(date -u) waiting for both zoom-v1 lanes"
mark "lane$gpu" waiting
until [[ -f "$prev/lane0.finished" && -f "$prev/lane1.finished" ]]; do
  if [[ -f "$root/stop" || -f "$prev/stop" ]]; then mark "lane$gpu" paused; exit 75; fi
  sleep 60
done
exec 9>"logs/refine-$gpu.lock"
flock -w 120 9 || { mark "lane$gpu" blocked; exit 3; }
if ! bash "$runner" env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m scripts.atlas gate; then
  mark "lane$gpu" blocked
  exit 4
fi
mark "lane$gpu" running
failed=0
for name in "${jobs[@]}"; do
  if [[ -f "$root/$name.legacy.done" ]]; then mark "$name" complete; continue; fi
  for phase in train segment change legacy; do
    if [[ -f "$root/$name.$phase.done" ]]; then continue; fi
    if [[ -f "$root/stop" || -f "$prev/stop" || $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then
      mark "$name" paused; mark "lane$gpu" paused; exit 75
    fi
    mark "$name" "$phase"
    echo "$(date -u) $name $phase"
    if ! bash "$runner" env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
         python -u -m scripts.atlas "$name" "$phase" >>"logs/atlas-$name-$phase.log" 2>&1 </dev/null; then
      mark "$name" "failed-$phase"
      echo "$(date -u) failed $name $phase"
      failed=1
      continue 2
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
done
if [[ $failed == 0 ]]; then
  mark "lane$gpu" complete
  touch "$root/lane$gpu.finished"
else
  mark "lane$gpu" incomplete
fi
exit "$failed"
