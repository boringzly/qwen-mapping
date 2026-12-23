#!/usr/bin/env bash
# Run from the training server project root with a separate read-only code tree.
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
test -f "$code/mapping.py"
test -d work/runs
mkdir -p "$code/runs" "$code/data"
exec docker run --rm --network none --shm-size 4g --gpus all --ulimit memlock=-1 -u 0 --cap-drop ALL \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/tmp/hf -e TOKENIZERS_PARALLELISM=false \
  -v "$code:/project:ro" -v "$PWD/work/runs:/project/runs" -v "$PWD/work/data:/project/data:ro" \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/inputs:/inputs:ro" -v "$PWD/data:/data:ro" -v "$PWD/tools:/tools:ro" \
  -w /project qwen-mapping:4b-20261216 "$@"
