#!/usr/bin/env bash
# One finite FIFO per card. Never interrupt an unrelated job. A failed arm cannot block the next arm.
set -euo pipefail
umask 077
root=work/runs/weekend-v1
log=logs/weekend
if [[ ${1:-status} == status ]];then
  date -u
  for f in "$root"/*.state; do [[ -e $f ]] || continue; echo "$(basename "$f"): $(cat "$f")";done
  exit 0
fi
gpu=$1
case "$gpu" in
  0) order=(B77 low repeat edge parcel_ref tiny align) ;;
  1) order=(C77 low77 wide contrast parcel hard combo) ;;
  *) exit 2 ;;
esac
mkdir -p "$root"
exec 7>"$log.$gpu.lock"
flock -n 7 || exit 3
for name in "${order[@]}";do
  [[ -e $root/$name.state ]] || echo queued >"$root/$name.state"
done
if [[ $gpu == 0 ]];then gate=B;else gate=C;fi
wait_card() {
  for _ in {1..240};do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    if [[ -e work/runs/extension-v1/$gate.legacy.done && $free =~ ^[0-9]+$ ]] && ((free>=23000));then
      return 0
    fi
    sleep 30
  done
  return 1
}
for name in "${order[@]}";do
  [[ ! -e $root/$name.done ]] || continue
  phases=(train segment change legacy)
  if [[ $name == parcel* ]]; then phases=(train segment boundary change legacy);fi
  failed=0
  for phase in "${phases[@]}";do
    [[ ! -e $root/$name.$phase.done ]] || continue
    ok=0
    for attempt in 1 2;do
      wait_card || { echo "Card unavailable, pausing queue";exit 4; }
      echo "$phase" >"$root/$name.state"
      echo "$(date -u) $name $phase attempt $attempt"
      if tools/container env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
         python -u -m scripts.weekend "$name" "$phase" >>"$log.$name.$phase.log" 2>&1;then
        touch "$root/$name.$phase.done"
        ok=1
        break
      fi
      sleep 20
    done
    if ((!ok));then
      echo "failed-$phase" >"$root/$name.state"
      echo "$(date -u) $name failed at $phase"
      failed=1
      break
    fi
  done
  if ((!failed));then
    echo complete >"$root/$name.state"
    touch "$root/$name.done"
  fi
done
echo "$(date -u) lane $gpu finished"
touch "$root/lane$gpu.finished"
