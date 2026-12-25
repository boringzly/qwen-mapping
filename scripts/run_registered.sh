#!/usr/bin/env bash
# Independent read-only use of the Qwen, SAM and aligned studies. No GPU devices.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
maps=work/runs/maps-v1
out=$maps/registered
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/summary.json" || exit 0
check_running(){
  test ! -e "$out/stop" && test ! -e "$maps/stop" || exit 75
  test "$(df -Pk work | awk 'NR==2 {print $4}')" -ge 83886080 || exit 75
}
panel(){
  bash "$script/flux_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u -m scripts.registered_panel "$1"
}
check_running
panel prepare
pids=()
for part in {0..3}; do
  test ! -s "$out/worker$part.json" || continue
  panel "$part" >>"logs/maps-registered-$part.log" 2>&1 &
  pids+=("$!")
  sleep 3
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
test "$failed" = 0
panel verify
echo "Waiting for aligned study"
while ! grep -qs '"stage": "complete"' "$maps/aligned/status.json"; do
  check_running
  test ! -e "$maps/aligned/stop" || exit 75
  test "$(date +%s)" -lt "$(TZ=Asia/Shanghai date -d '2026-12-28 08:00' +%s)" || exit 75
  sleep 30
done
check_running
panel score
