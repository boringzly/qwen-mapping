#!/usr/bin/env bash
# Run after training and the private gallery have released both devices.
set -euo pipefail
umask 077
root=work/runs/objects-v1
exec 9>logs/land-audit.lock
flock -n 9 || { echo "Audit already active"; exit 2; }
if [[ ${1:-} == wait ]]; then
  until [[ -s $root/private-land.json && -e $root/masks-complete && -s $root/MASKS.md &&
            $(tail -1 logs/masks-v1.log) == complete ]]; do
    if ((SECONDS > 32400)); then echo "Inspect training queue"; exit 3; fi
    sleep 60
  done
fi
[[ -s $root/private-land.json && -s $root/MASKS.md && -e $root/masks-complete ]]
exec 7>logs/masks-v1.lock
flock -w 120 7 || { echo "Main study still active"; exit 2; }
run() {
  tools/container env "CUDA_VISIBLE_DEVICES=$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m "scripts.$2" "${@:3}"
}
lane() {
  local gpu=$1 free name
  shift
  for name in "$@"; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[0-9]+$ ]] && ((free >= 13500)) || { echo "GPU $gpu busy"; exit 3; }
    run "$gpu" land_audit "$name"
  done
}
lane 0 fixed repeat contour & first=$!
lane 1 diverse align & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
if ((failed)); then echo "Inspect audit"; exit 1; fi
run "" mask_report
grep -q "同图换类与大类内部覆盖" "$root/MASKS.md"
echo complete
