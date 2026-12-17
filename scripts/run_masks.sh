#!/usr/bin/env bash
# Dedicated matched continuations. Staging waits until the fixed/mixed study is fully released.
set -euo pipefail
umask 077
root=work/runs/objects-v1
log=logs/masks-v1
if [[ ${1:-status} == status ]]; then
  date -u
  for name in repeat diverse contour align; do
    stage=waiting
    if [[ -f $root/$name.state ]]; then stage=$(cat "$root/$name.state"); fi
    echo "$name $stage"
    if [[ $stage == train && -s $root/$name/logging.jsonl ]]; then tail -1 "$root/$name/logging.jsonl"; fi
    if [[ -d $root/$name ]]; then find "$root/$name" -name '*checked.json' -printf '%P\n' | sort; fi
  done
  exit 0
fi
[[ $1 == train ]] || exit 2
exec 7>"$log.lock"
flock -n 7 || { echo "Already active"; exit 2; }
until [[ -s $root/RESULTS.md && -s $root/private-gallery.json && -e $root/complete &&
         $(tail -1 logs/objects-queue.log) == complete ]]; do
  if ((SECONDS > 28800)); then echo "Inspect fixed/mixed study"; exit 3; fi
  sleep 60
done
if [[ $# -gt 1 ]]; then
  [[ $# -eq 3 && $2 =~ ^logs/masks-release-[0-9]+\.tar$ && $3 =~ ^[a-f0-9]{64}$ ]] || exit 4
  echo "$3  $2" | sha256sum -c -
  tar -xf "$2" -C work --no-same-owner
fi
run() {
  tools/container env "CUDA_VISIBLE_DEVICES=$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m "scripts.$2" "${@:3}"
}
if [[ ! -e $root/masks-complete ]]; then
  run "" land_experiment verify
  run "" mask_report --watch >>"$log.dashboard.log" 2>&1 7>&- &
  watcher=$!
  trap 'kill "$watcher" 2>/dev/null || true' EXIT
  lane() {
    local gpu=$1 name=$2 phase free required
    if [[ -f $root/$name.state && $(cat "$root/$name.state") == complete ]]; then return 0; fi
    for phase in train broad scenes new pilot stress legacy queries change; do
      required=13500
      if [[ $phase == train ]]; then required=23000; fi
      free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
      if [[ ! $free =~ ^[0-9]+$ ]] || ((free < required)); then echo "GPU $gpu busy"; return 3; fi
      echo "$phase" >"$root/$name.state"
      echo "$(date -u) $name $phase"
      if [[ $phase == stress ]]; then
        if [[ $name == repeat ]]; then run "$gpu" mask_stress fixed >>"$log.fixed.log" 2>&1; fi
        run "$gpu" mask_stress "$name" >>"$log.$name.log" 2>&1
      else
        run "$gpu" land_experiment "$name" "$phase" >>"$log.$name.log" 2>&1
      fi
    done
    echo complete >"$root/$name.state"
  }
  study() {
    if [[ $1 == 0 && ! -f $root/fixed/reword/checked.json ]]; then
      run 0 land_experiment fixed broad >>"$log.fixed.log" 2>&1
    fi
    lane "$1" "$2"
    lane "$1" "$3"
  }
  study 0 repeat contour & first=$!
  study 1 diverse align & second=$!
  failed=0
  wait "$first" || failed=1
  wait "$second" || failed=1
  if ((failed)); then echo "Inspect logs"; exit 1; fi
  touch "$root/masks-complete"
  wait "$watcher"
  trap - EXIT
fi
run "" mask_report
if [[ ! -s $root/private-land.json ]]; then
  free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ $free =~ ^[0-9]+$ ]] && ((free >= 13500)) || { echo 'GPU 0 busy'; exit 3; }
  run 0 land_gallery
fi
echo complete
