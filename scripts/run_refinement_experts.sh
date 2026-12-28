#!/usr/bin/env bash
# Full validation replays on CPU, independent of both training lanes.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
root=work/runs/refinement-v1
test -s "$root/ready.json"
exec 9>>"$root/expert-controller.lock"
flock -n 9 || exit 3
for key in "$@";do
  case "$key" in rgb_context|rgb_aligned|context_3ep|refined_3ep) ;; *) exit 2;; esac
done
for action in score check;do
  test ! -e "$root/stop" || exit 75
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 14 \
      python -u -m scripts.refinement_experts "$action" "$@"
done
