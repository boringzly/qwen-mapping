#!/usr/bin/env bash
# One queue per device, launched from the project root. No dependency on a live SSH session.
set -euo pipefail
umask 077
gpu=${1:?GPU index}
case "$gpu" in
  0) jobs=(control77 replay land both combined fresh77) ;;
  1) jobs=(local77 fresh change guard guardcd combined77) ;;
  *) exit 2 ;;
esac
root=work/runs/zoom-v1
mkdir -p "$root"
exec 9>"logs/refine-$gpu.lock"
flock -n 9 || exit 3
test -f work/runs/coverage-v1/local.legacy.done
test -f work/runs/coverage-v1/control.legacy.done
mark() {
  printf '%s\n' "$2" > "$root/$1.state.tmp"
  mv "$root/$1.state.tmp" "$root/$1.state"
}
failed=0
for name in "${jobs[@]}"; do
  if [[ -f "$root/$name.legacy.done" ]]; then continue; fi
  if [[ "$name" != control77 && "$name" != local77 && "$name" != replay && ! -f "$root/data.ready" ]]; then
    mark "$name" waiting-data
    echo "$(date -u) missing data for $name"
    exit 4
  fi
  for phase in train segment change legacy; do
    if [[ -f "$root/$name.$phase.done" ]]; then continue; fi
    if [[ -f "$root/stop" || $(df -Pk work | awk 'NR==2 {print $4}') -lt 31457280 ]]; then
      mark "$name" paused
      exit 75
    fi
    mark "$name" "$phase"
    echo "$(date -u) $name $phase"
    if ! tools/container env CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
         python -u -m scripts.zoom "$name" "$phase" >>"logs/zoom-$name-$phase.log" 2>&1 </dev/null; then
      mark "$name" "failed-$phase"
      echo "$(date -u) failed $name $phase"
      failed=1
      continue 2
    fi
    touch "$root/$name.$phase.done"
  done
  mark "$name" complete
  echo "$(date -u) complete $name"
done
if [[ $failed == 0 ]]; then touch "$root/lane$gpu.finished"; fi
exit "$failed"
