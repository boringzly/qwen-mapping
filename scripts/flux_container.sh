#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
test -s "$code/scripts/map_panel.py"
test -d work/runs
mkdir -p "$code/runs"
threads=12
if [[ ${2:-} == mapping.py || ${2:-} == ./mapping.py ]]; then threads=2; fi
exec docker run --rm --network none --shm-size 4g --cap-drop ALL \
    -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS="$threads" \
    -e HF_HOME=/tmp/hf -v "$code:/project:ro" -v "$PWD/work/runs:/project/runs" \
    -v "$PWD/models:/models:ro" -v "$PWD/data:/data:ro" -v "$PWD/inputs:/inputs:ro" \
    -w /project qwen-mapping:flux-1225-02 "$@"
