#!/usr/bin/env bash
# DINOv3 (access granted 11/3): zero-shot embeddings of the GT crops -> C4/C5/C6 evaluation (same protocol as the other
# backbones) -> backbone fine-tuning of the best ViT-B variant (chosen on S02) -> evaluation of the fine-tuned model.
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
P=.venv/bin/python
E=.env312/bin/python
M="dinov3_s dinov3_b dinov3_b_gem dinov3_b_cat dinov3_l"
step emb_dinov3 ./run_safe.sh 10G logs/alt/emb_dinov3.log $P exp4b_embed.py --scen S02 S05 --models $M
step emb_dinov3_s04 ./run_safe.sh 10G logs/alt/emb_dinov3_s04.log $P exp4b_embed.py --scen S04 --models dinov3_b dinov3_b_cat dinov3_l
step alt4_dinov3 ./run_safe.sh 8G logs/alt/alt4_dinov3.log $E alt4_matching.py --models $M --tag _dinov3
BASE=$($E -c "
import json; d = json.load(open('results/alt4_matching_S02_S05_dinov3.json'))
print(max(['dinov3_b', 'dinov3_b_gem', 'dinov3_b_cat'], key=lambda m: d[m]['C4 img->wmean']['S02']['mAP']))")
echo "$(date +%F_%T) fine-tune base chosen on S02: $BASE" >> "$STEPS"
step ft_dinov3b ./run_safe.sh 14G logs/alt/ft_dinov3b.log $P alt3_reid_finetune.py --base "$BASE" --tag dinov3b_s134
step emb_ft_dinov3 ./run_safe.sh 10G logs/alt/emb_ft_dinov3.log $P exp4b_embed.py --scen S02 S04 S05 --models ft_dinov3b_s134
step alt4_ft_dinov3 ./run_safe.sh 8G logs/alt/alt4_ft_dinov3.log $E alt4_matching.py --models ft_dinov3b_s134 --tag _ft_dinov3
touch logs/alt/dinov3.done
