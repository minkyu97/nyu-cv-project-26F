#!/usr/bin/env bash
# Alt GPU queue 3 (after alt_run_gpu2.sh): SigLIP2-base fine-tuning, BoT-SORT+ReID online tracking on the sampled
# subset, clean (nothing else running) detector speed benchmark, and embeddings of the e2e galleries with the new models.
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
until [ -f logs/alt/gpu2.done ]; do sleep 15; done
P=.venv/bin/python
step ft_siglip2b ./run_safe.sh 14G logs/alt/ft_siglip2b.log $P alt3_reid_finetune.py --base siglip2_b --tag siglip2b_s134
step emb_ft_siglip2b ./run_safe.sh 10G logs/alt/emb_ft_siglip2b.log $P exp4b_embed.py --scen S02 S05 --models ft_siglip2b_s134
for s in "S02 600 c006 c007 c008 c009" "S05 1000 c010 c016 c020 c025 c029 c033"; do
  set -- $s; sc=$1; n=$2; shift 2
  step "botsort_reid_$sc" ./run_safe.sh 10G "logs/alt/botsort_reid_$sc.log" $P exp2_yolo_bytetrack.py --scen "$sc" --cams "$@" \
      --model yolo26x.pt --imgsz 640 --tracker trackers/botsort_reid.yaml --max-frames "$n" --tag yolo26x_640_botsort_reid
done
for d in yolo26x yolo26m rtdetr-x dfine-x rfdetr-b; do  # clean speed: S02 c009, 600 frames, nothing else running
  step "speed_$d" ./run_safe.sh 10G "logs/alt/speed_$d.log" $P alt1_detect_cache.py --det "$d" --scen S02 --cams c009 --max-frames 600 --stats-tag _speed
done
step emb_e2e_new ./run_safe.sh 10G logs/alt/emb_e2e_new.log $P exp4b_embed.py --crops cache/crops_e2e_trk --scen S05 --models siglip2_b ft_clipreid_s134 ft_siglip2b_s134
step emb_e2e_det_new ./run_safe.sh 10G logs/alt/emb_e2e_det_new.log $P exp4b_embed.py --crops cache/crops_e2e_det --scen S05 --models siglip2_b ft_clipreid_s134 ft_siglip2b_s134
touch logs/alt/gpu3.done
