#!/usr/bin/env bash
# Re-run every speed-dependent measurement on an otherwise idle, un-throttled GPU, then redo the S05
# pipeline on all frames (it was cut to 2000 frames only because the throttled GPU was too slow).
# Each step's start/end time and the GPU's other compute processes are logged to logs/rerun_steps.log,
# so its window in logs/gpu_watch.log can be checked for throttling afterwards.
set -u
cd "$(dirname "$0")"
STEPS=logs/rerun_steps.log
: > "$STEPS"

gpu_busy() {  # busy = >2.5 GB used, >15% utilisation (anything other than us), or still hot (>= 75 C)
  read -r used util temp < <(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr -d ',')
  [ "$used" -gt 2500 ] || [ "$util" -gt 15 ] || [ "$temp" -ge 75 ]
}
echo "$(date +%F_%T) waiting for an idle, cool (<75 C) GPU" >> "$STEPS"
idle=0
while [ $idle -lt 12 ]; do  # 12 consecutive idle samples = 1 minute
  if gpu_busy; then idle=0; else idle=$((idle + 1)); fi
  sleep 5
done
touch logs/rerun.started

step() {  # step <name> <command...>
  local name=$1; shift
  echo "$(date +%F_%T) START $name | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
  "$@"
  local rc=$?
  echo "$(date +%F_%T) END   $name rc=$rc | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
}

# ── A. speed benchmarks (GPU alone) ──
step matmul ./run_safe.sh 6G logs/bench2_matmul.log .venv/bin/python bench_matmul.py
for cfg in "yolo26x 640" "yolo26x 1280" "yolo11x 1280" "yolo26l 640" "yolo26m 640"; do
  set -- $cfg
  step "yolo_$1_$2" ./run_safe.sh 8G "logs/bench2_$1_$2.log" .venv/bin/python exp2_yolo_bytetrack.py --scen S02 --cams c009 \
      --model "$1.pt" --imgsz "$2" --max-frames 300 --tag "bench2_$1_$2"
done
step sam31_obj16_b4 ./run_safe.sh 18G logs/bench2_sam31_obj16.log .venv/bin/python ../poc-sam/exp1_sam_clip.py --version sam3.1 \
    --scen S02 --cam c009 --start 1 --prompt car --max-obj 16 --batch 4 --tag _bench2 --no-eval
step sam31_obj32_b2 ./run_safe.sh 18G logs/bench2_sam31_obj32.log .venv/bin/python ../poc-sam/exp1_sam_clip.py --version sam3.1 \
    --scen S02 --cam c009 --start 1 --prompt car --max-obj 32 --batch 2 --tag _obj32b2_bench2 --no-eval
step sam3_90 ./run_safe.sh 18G logs/bench2_sam3_90.log .venv/bin/python ../poc-sam/exp1_sam_clip.py --version sam3 \
    --scen S02 --cam c009 --start 1 --length 90 --prompt car --offload-state --tag _bench2 --no-eval
step embed ./run_safe.sh 10G logs/bench2_embed.log .venv/bin/python exp4b_embed.py --crops cache/crops_bench --scen S02 \
    --models dinov2_b clip_b16 clipreid_pt_c05 siglip2_reid
touch logs/rerun.bench_done

# ── B. S05 on all frames ──
mkdir -p results/exp2_tracks/_s05_first2000_backup
for c in c018 c019 c020 c021 c022 c023 c024 c025 c026 c027 c028 c029 c033 c034 c035 c036; do
  mv -n "results/exp2_tracks/yolo26x_640_bytetrack/S05_$c.npy" results/exp2_tracks/_s05_first2000_backup/ 2>/dev/null
done
step yolo_s05_full ./run_safe.sh 10G logs/exp2_full_S05_all.log .venv/bin/python exp2_yolo_bytetrack.py --scen S05 \
    --cams c018 c019 c020 c021 c022 c023 c024 c025 c026 c027 c028 c029 c033 c034 c035 c036 \
    --model yolo26x.pt --imgsz 640 --tag yolo26x_640_bytetrack
step exp5a_s05 ./run_safe.sh 6G logs/exp5a_S05_all.log .env312/bin/python exp5a_filter_map.py --scen S05
rm -rf cache/crops_pred/S05 cache/crops_pred/index_S05.json cache/crops_pred/emb/*_S05.npy
step crops_pred_s05 ./run_safe.sh 6G logs/exp5_crops_pred_S05_all.log .env312/bin/python exp4a_extract_crops.py --scen S05 \
    --k 5 --source results/exp2_tracks/yolo26x_640_bytetrack_filtered --min-len 0 --out cache/crops_pred
step embed_pred_s05 ./run_safe.sh 10G logs/exp4b_embed_pred_S05_all.log .venv/bin/python exp4b_embed.py --crops cache/crops_pred \
    --scen S05 --models clipreid_pt_c05 clip_b16 siglip2_reid
touch logs/rerun.done
