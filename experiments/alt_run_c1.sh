#!/usr/bin/env bash
# Alt C1: cache detections on the sampled benchmark subset (not the whole dataset):
#   S02: all 4 cameras, frames 1-600   |   S05: 6 cameras (c010 c016 c020 c025 c029 c033), frames 1-1000
#   YOLO26x additionally on all 19 S05 cameras, frames 1-1000 (gallery for the end-to-end comparison)
#   OWLv2 (open-vocabulary reference) only on S02 c009, frames 1-200 (too slow for more)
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
S05_SUB="c010 c016 c020 c025 c029 c033"
for d in yolo26x yolo26m rtdetr-x dfine-x rfdetr-b; do
  step "det_${d}_S02" ./run_safe.sh 10G "logs/alt/det_${d}_S02.log" .venv/bin/python alt1_detect_cache.py --det "$d" --scen S02 --max-frames 600
  if [ "$d" = yolo26x ]; then
    step "det_${d}_S05" ./run_safe.sh 10G "logs/alt/det_${d}_S05.log" .venv/bin/python alt1_detect_cache.py --det "$d" --scen S05 --max-frames 1000
  else
    step "det_${d}_S05" ./run_safe.sh 10G "logs/alt/det_${d}_S05.log" .venv/bin/python alt1_detect_cache.py --det "$d" --scen S05 --cams $S05_SUB --max-frames 1000
  fi
done
step det_owlv2_S02 ./run_safe.sh 10G logs/alt/det_owlv2-b_S02.log .venv/bin/python alt1_detect_cache.py --det owlv2-b --scen S02 --cams c009 --max-frames 200 --bs 4
touch logs/alt/c1.done
