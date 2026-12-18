#!/usr/bin/env bash
# Run from the server project directory using its existing isolated Docker wrapper.
set -euo pipefail
umask 077
root=work/runs/nir-v1
log=logs/nir-v1
if [[ ${1:-status} == status ]]; then
  date -u
  for n in rgb dual distill fusion dropout rgb77 distill77; do
    phase=waiting
    if [[ -s $root/$n.state ]];then phase=$(cat "$root/$n.state");fi
    printf '%s %s ' "$n" "$phase"
    if [[ $phase == train && -s $root/$n/logging.jsonl ]];then
      tail -1 "$root/$n/logging.jsonl" |cut -c1-380
    else
      echo
    fi
  done
  exit 0
fi
[[ $1 == train ]] || exit 2
exec 7>"$log.lock"
flock -n 7 || { echo "Study already active"; exit 2; }
mkdir -p "$root"
run() {
  tools/container env "CUDA_VISIBLE_DEVICES=$1" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    python -u -m "scripts.$2" "${@:3}"
}
lane() {
  local gpu=$1 name phase free min
  shift
  for name in "$@";do
    if [[ -s $root/$name.state && $(cat "$root/$name.state") == complete ]];then continue;fi
    for phase in train evaluate;do
      if [[ $name == rgb && $phase == train ]];then continue;fi
      min=13500
      if [[ $phase == train ]];then min=23000;fi
      free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
      [[ $free =~ ^[0-9]+$ ]] && (( free >= min )) || { echo "Device $gpu busy"; exit 3; }
      echo "$(date -u) $gpu $name $phase"
      echo "$phase" >"$root/$name.state"
      if [[ $phase == train ]];then
        run "$gpu" nir_experiment "$name" >>"$log.$name.log" 2>&1
      else
        run "$gpu" nir_eval "$name" >>"$log.$name.log" 2>&1
      fi
    done
    echo complete >"$root/$name.state"
  done
}
if [[ ! -e $root/complete ]];then
  run "" nir_experiment rgb
  lane 0 dual fusion rgb77 rgb & first=$!
  lane 1 distill dropout distill77 & second=$!
  failed=0
  wait "$first" || failed=1
  wait "$second" || failed=1
  if ((failed));then echo "Inspect study logs";exit 1;fi
  touch "$root/complete"
fi
run "" nir_report
echo complete
