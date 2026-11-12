#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1-} == crops ]]; then
  shift
  exec uv run --locked python extract_crops.py \
    --dataset "${CITYFLOW_DATASET:-../../dataset/AICity22_Track1_MTMC_Tracking}" \
    --out cache/crops_gt "$@"
fi
if [[ ${1-} == onnx ]]; then
  shift
  exec uv run --locked --extra onnx python reproduce.py --model siglip2_reid --dtype float32 \
    --crops cache/crops_gt --out cache/matching-results.json "$@"
fi
exec uv run --locked python reproduce.py --crops cache/crops_gt --out cache/matching-results.json "$@"
