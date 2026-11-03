#!/usr/bin/env bash
# DINOv3 ViT-L re-run in bf16 (the fp16 run of alt_run_dinov3.sh produced all-NaN embeddings), after that queue ends.
set -u
cd "$(dirname "$0")"
STEPS=logs/alt/steps.log
step() {
  local name=$1; shift
  echo "$(date +%F_%T) START $name | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
  "$@"
  local rc=$?
  echo "$(date +%F_%T) END   $name rc=$rc | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
}
until [ -f logs/alt/dinov3.done ]; do sleep 15; done
step emb_dinov3_l_bf16 ./run_safe.sh 10G logs/alt/emb_dinov3_l_bf16.log .venv/bin/python exp4b_embed.py --scen S02 S04 S05 --models dinov3_l
step alt4_dinov3_l ./run_safe.sh 8G logs/alt/alt4_dinov3_l.log .env312/bin/python alt4_matching.py --models dinov3_l --tag _dinov3l
touch logs/alt/dinov3_l.done
