#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec uv run --locked python reproduce.py \
  --dataset "${CITYFLOW_DATASET:-../../dataset/AICity22_Track1_MTMC_Tracking}" \
  --out cache/detector-results.json "$@"
