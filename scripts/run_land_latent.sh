#!/usr/bin/env bash
# CPU-only. An independent job seals the labels before this training reader starts.
set -euo pipefail
umask 077
script=$(cd "$(dirname "$0")" && pwd)
base=work/runs/maps-v1
out="$base/land-latent"
test -s "$out/smoke.json"
exec 9>"$out/run.lock"
flock -n 9 || exit 0
test ! -s "$out/verified.sha256" || exit 0
guard(){
    for dir in "$base" "$out" "$base/label-latents" "$base/land-support-v2"; do
        test ! -e "$dir/stop" || exit 75
    done
    [[ $(df -Pk work | awk 'NR==2 {print $4}') -gt 314572800 ]] || exit 75
    if [[ ! -s "$out/status.json" && $(date -u +%Y%m%d%H%M) -ge 202612280000 ]]; then exit 0; fi
}
run(){
    guard
    bash "$script/flux_container.sh" env PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        nice -n 16 python -u -m "$1" "$2"
}
echo "Waiting for complete training label index"
while [[ ! -s "$base/label-latents/checked.json" ]]; do
    guard
    sleep 90
done
if [[ ! -s "$out/inference.json" ]]; then
    run scripts.flux_label_cache check
    run scripts.land_latent train
fi
run scripts.land_latent evaluate
run scripts.land_latent audit
run scripts.land_latent audit
cd "$out"
sha256sum plan.json inference.json predictions.json rgb-index.json scores.json audit.json private-gallery.json >verified.tmp
sha256sum --check verified.tmp
mv verified.tmp verified.sha256
echo 'Verified land latent study'
