#!/usr/bin/env bash
# Launch at the server workspace root. The actual work is done in the existing offline image.
set -euo pipefail
umask 077
mode=${1:-status}
out=work/runs/night-v1
log=logs/night-v1
if [[ $mode == status ]]; then
  date -u
  tail -1 logs/change-index-v1.log
  if [[ -s logs/cd-full-v1.prepare.log ]]; then tail -4 logs/cd-full-v1.prepare.log; fi
  if [[ -s work/runs/full768-v1/change-validation/result.json ]]; then echo "validation baseline saved"; fi
  if [[ -e $log.state ]]; then
    cat "$log.state"
    if flock -n "$log.lock" true; then echo "queue stopped"; else echo "queue running"; fi
  fi
  if [[ -d $out ]]; then
    for f in "$out"/lane-*.state; do
      [[ -s $f ]] || continue
      cat "$f"
      read -r timestamp name stage rest <"$f" || true
      if [[ ${stage:-} == train && -s $out/$name/logging.jsonl ]]; then tail -1 "$out/$name/logging.jsonl"; fi
    done
    find "$out" -name checked.json -printf '%h\n' | sort
  fi
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
  exit 0
fi
[[ $mode == start || $mode == resume ]] || exit 2
exec 9>"$log.lock"
flock -n 9 || { echo "Queue already active"; exit 2; }
if [[ $mode == start ]]; then
  [[ ! -e $out && ! -e data/cd-ratio-v1 ]] || { echo "Outputs already exist"; exit 2; }
  mkdir "$out"
else
  [[ -d $out && ! -e $out/complete ]] || exit 2
fi
state() {
  phase=$1
  echo "$(date -u +%FT%TZ) $phase pid=$$" >"$log.state.tmp"
  mv "$log.state.tmp" "$log.state"
}
phase=init
trap 'code=$?; if ((code)); then state "failed-$phase-$code"; fi' EXIT
state wait-index
until [[ -s data/change-index-v1/complete.json ]] && grep -qx complete logs/cd-full-v1.prepare.log; do
  if (( SECONDS > 10800 )); then echo "Check full pool prerequisites"; exit 3; fi
  sleep 30
done
state data
(cd data/blue17 && sha256sum -c SHA256SUMS)
(cd data/cd-full-v1 && sha256sum -c SHA256SUMS)
(cd data/cd-val-v1 && sha256sum -c SHA256SUMS)
if [[ ! -s data/cd-ratio-v1/audit.json ]]; then
  tools/container env CUDA_VISIBLE_DEVICES= python -u -m scripts.ratio_data --out /data/cd-ratio-v1 \
    --units 100 --seed 42 >"$log.data.log" 2>&1
fi
for arm in equal double; do (cd data/cd-ratio-v1/"$arm" && sha256sum -c SHA256SUMS); done
state wait-baseline
until [[ -s work/runs/full768-v1/change-validation/result.json ]]; do
  if (( SECONDS > 14400 )); then echo "Check baseline"; exit 4; fi
  sleep 30
done
state wait-gpus
while true; do
  if nvidia-smi -i 0,1 --query-gpu=memory.used --format=csv,noheader,nounits | \
    awk '$1 !~ /^[0-9]+$/ || $1 > 512 {bad=1} END {exit (NR!=2 || bad)}'; then break; fi
  if (( SECONDS > 18000 )); then echo "GPUs busy"; exit 5; fi
  sleep 30
done
state running
pids=()
for i in 0 1; do
  tools/container env "CUDA_VISIBLE_DEVICES=$i" OMP_NUM_THREADS=2 python -u -m scripts.night lane \
    --index "$i" >>"$log.$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
state report
tools/container env CUDA_VISIBLE_DEVICES= python -m scripts.night report
if ((failed)); then echo "Inspect lane logs"; exit 6; fi
touch "$out/complete"
state complete
