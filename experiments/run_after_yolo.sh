#!/usr/bin/env bash
# After YOLO S05 finishes: GPU -> SAM3.1 chunks (alone) then embeddings; CPU (in parallel) -> S05 filter/label/crops.
set -u
cd "$(dirname "$0")"
while pgrep -f "[e]xp2_yolo_bytetrack.py --scen S05" > /dev/null; do sleep 15; done
(
  ./run_safe.sh 6G logs/exp5a_S05.log .env312/bin/python exp5a_filter_map.py --scen S05 --max-frame 2000
  ./run_safe.sh 6G logs/exp5_crops_pred_S05.log .env312/bin/python exp4a_extract_crops.py --scen S05 --k 5 \
      --source results/exp2_tracks/yolo26x_640_bytetrack_filtered --min-len 0 --out cache/crops_pred
) &
CPU_PID=$!
(cd ../poc-sam && GPU_FRACTION=0.85 BATCH=2 ./exp3_run_chunks.sh S02 c009 300 30 1110) > logs/exp3_driver.log 2>&1  # SAM scripts live in ../poc-sam
wait $CPU_PID
./run_safe.sh 10G logs/exp4b_embed_pred_S05.log .venv/bin/python exp4b_embed.py --crops cache/crops_pred --scen S05 \
    --models clipreid_pt_c05 clip_b16
./run_safe.sh 10G logs/exp4b_embed_pred_siglip.log .venv/bin/python exp4b_embed.py --crops cache/crops_pred --scen S02 S05 \
    --models siglip2_reid
echo done > logs/run_after_yolo.done
