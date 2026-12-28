#!/usr/bin/env bash
# Full validation replays on CPU, independent of both training lanes.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
study=${QRS_REFINEMENT:-paired}
case "$study" in
  paired) root=work/runs/refinement-v1;;
  ablation) root=work/runs/ablation-v1;;
  *) exit 2;;
esac
test -s "$root/ready.json"
exec 9>>"$root/expert-controller.lock"
flock -n 9 || exit 3
test "$#" -gt 0
for key in "$@";do
  case "$study:$key" in
    paired:rgb_context|paired:rgb_aligned|paired:context_3ep|paired:refined_3ep|ablation:map_3ep|ablation:candidate_3ep) ;;
    *) exit 2;;
  esac
done
for action in score check;do
  test ! -e "$root/stop" || exit 75
  bash "$script/flux_container.sh" env QRS_REFINEMENT="$study" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 14 \
      python -u -m scripts.refinement_experts "$action" "$@"
done
