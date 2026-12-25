#!/usr/bin/env bash
# Isolated CPU pilot, sharing only private run artifacts and read-only inputs.
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
test -s "$code/scripts/sam31_panel.py"
test -d work/runs
mkdir -p "$code/runs"
test -f models/sam3.1/sam3.1_multiplex.pt
demo=()
if test -f work/data/demo/summary.json; then
  mkdir -p "$code/data/demo"
  demo=(-v "$PWD/work/data/demo:/project/data/demo:ro")
fi
exec docker run --rm --network none --shm-size 3g --cap-drop ALL \
  -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=8 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/tmp/hf -e TOKENIZERS_PARALLELISM=false \
  -v "$code:/project:ro" -v "$PWD/work/runs:/project/runs" \
  -v "$PWD/models:/models:ro" -v "$PWD/data:/data:ro" -v "$PWD/inputs:/inputs:ro" \
  "${demo[@]}" -w /project qwen-mapping:sam31-cpu-1225 "$@"
