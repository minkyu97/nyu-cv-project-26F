#!/usr/bin/env bash
# Alt GPU queue 2 (after alt_run_c1.sh): embeddings for the new backbones and galleries, background-suppressed
# crops, the CLIP-ReID fine-tuning run. Uses only already-extracted crops (no new video preprocessing).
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
until [ -f logs/alt/c1.done ]; do sleep 15; done
P=.venv/bin/python
step emb_generic ./run_safe.sh 10G logs/alt/emb_generic.log $P exp4b_embed.py --scen S02 S05 --models siglip2_b pe_core_b
step emb_s04 ./run_safe.sh 10G logs/alt/emb_s04.log $P exp4b_embed.py --scen S04 --models siglip2_reid
step emb_e2e_trk ./run_safe.sh 10G logs/alt/emb_e2e_trk.log $P exp4b_embed.py --crops cache/crops_e2e_trk --scen S05 --models clipreid_pt_c05 siglip2_reid
step emb_e2e_det ./run_safe.sh 10G logs/alt/emb_e2e_det.log $P exp4b_embed.py --crops cache/crops_e2e_det --scen S05 --models clipreid_pt_c05 siglip2_reid
step seg_crops ./run_safe.sh 10G logs/alt/seg_crops.log $P alt4_seg_crops.py --scen S02 S05
step emb_seg ./run_safe.sh 10G logs/alt/emb_seg.log $P exp4b_embed.py --crops cache/crops_gt_seg --scen S02 S05 --models clipreid_pt_c05 siglip2_reid
step ft_clipreid ./run_safe.sh 14G logs/alt/ft_clipreid.log $P alt3_reid_finetune.py --base clipreid_pt_c05 --tag clipreid_s134
step emb_ft_clipreid ./run_safe.sh 10G logs/alt/emb_ft_clipreid.log $P exp4b_embed.py --scen S02 S05 --models ft_clipreid_s134
touch logs/alt/gpu2.done
