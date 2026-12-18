#!/usr/bin/env bash
# From the server project directory. One lane per GPU, phases specified as A/train etc.
set -euo pipefail
umask 077
root=work/runs/extension-v1
log=logs/extension
if [[ ${1:-} == study ]];then
  bash "$0" 0 A/train A/segment A/change A/legacy & first=$!
  bash "$0" 1 B/train B/segment prior/segment C/train C/segment C/change C/legacy & second=$!
  failed=0
  wait "$first" || failed=1
  if (( !failed ));then bash "$0" finish0 || failed=1;fi
  wait "$second" || failed=1
  exit "$failed"
fi
if [[ ${1:-} == finish0 ]];then
  # Wait outside the GPU lock. Never race a concurrent B training or segmentation job.
  for _ in {1..600};do
    if [[ -f $root/A.legacy.done && -f $root/B.segment.done ]];then
      exec bash "$0" 0 B/change B/legacy
    fi
    sleep 30
  done
  exit 6
fi
if [[ ${1:-status} == status ]];then
  date -u
  for n in prior A B C;do
    echo -n "$n "
    if [[ -f "$root/$n.state" ]];then
      s=$(cat "$root/$n.state")
      echo -n "$s "
      if [[ $s == train && -s $root/$n/logging.jsonl ]];then
        tail -1 "$root/$n/logging.jsonl" |sed 's/.*"global_step/"global_step/'|cut -c1-130
      else echo;fi
    else echo waiting;fi
  done
  exit
fi
gpu=$1;shift
[[ $gpu == 0 || $gpu == 1 ]]
mkdir -p "$root"
exec 7>"$log.gpu$gpu.lock"
flock -n 7 || exit 2
for item in "$@";do
  [[ $item =~ ^(prior|A|B|C)/(train|segment|legacy|change)$ ]] || exit 3
  name=${item%/*}
  phase=${item#*/}
  [[ ! -e $root/$name.$phase.done ]] || continue
  exec 8>"$log.$name.lock"
  flock -n 8 || exit 4
  free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
  [[ $free =~ ^[0-9]+$ ]] && ((free >= 23000)) || { echo "GPU $gpu in use"; exit 5; }
  echo "$(date -u) $gpu $item"
  echo "$phase" >"$root/$name.state"
  tools/container env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    python -u -m scripts.extension_experiment "$name" "$phase" >>"$log.$name.$phase.log" 2>&1
  touch "$root/$name.$phase.done"
  echo "$phase-done" >"$root/$name.state"
  flock -u 8
done
echo "$(date -u) lane $gpu done"
