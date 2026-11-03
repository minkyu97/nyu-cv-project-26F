#!/usr/bin/env bash
# Part 2 of the un-throttled re-run (after rerun_unthrottled.sh):
#   1) YOLO speed again with 1000 frames and warm-up excluded (the 300-frame runs were dominated by start-up),
#      alone on the machine because YOLO+ByteTrack is partly CPU-bound;
#   2) S05 evaluations on all frames (CPU, Python 3.12 env).
set -u
cd "$(dirname "$0")"
STEPS=logs/rerun_steps.log
until [ -f logs/rerun.done ]; do sleep 20; done

step() {
  local name=$1; shift
  echo "$(date +%F_%T) START $name | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
  "$@"
  local rc=$?
  echo "$(date +%F_%T) END   $name rc=$rc | other GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$STEPS"
}

for cfg in "yolo26x 640" "yolo26x 1280" "yolo11x 1280" "yolo26l 640" "yolo26m 640"; do
  set -- $cfg
  step "yolo1k_$1_$2" ./run_safe.sh 8G "logs/bench3_$1_$2.log" .venv/bin/python exp2_yolo_bytetrack.py --scen S02 --cams c009 \
      --model "$1.pt" --imgsz "$2" --max-frames 1000 --tag "bench3_$1_$2"
done
touch logs/rerun.yolo1k_done

E=.env312/bin/python
step mtsc_summary ./run_safe.sh 6G logs/exp2_mtsc_summary_all.log $E -c "
import numpy as np
from common import cams, eval_tracks_vs_gt, load_gt, save_json
out = {}
for scen in ('S02', 'S05'):
    es = []
    for cam in cams(scen):
        e = eval_tracks_vs_gt(np.load(f'results/exp2_tracks/yolo26x_640_bytetrack/{scen}_{cam}.npy')[:, :6], load_gt(scen, cam))
        es.append(e); out[f'{scen}_{cam}'] = e
    keys = ['recall', 'idf1', 'idp', 'idr', 'pred_ids_per_gt_track', 'dominant_id_coverage']
    agg = {k: float(np.mean([e[k] for e in es])) for k in keys}
    agg['num_switches'] = float(np.sum([e['num_switches'] for e in es])); agg['gt_tracks'] = int(np.sum([e['gt_tracks'] for e in es]))
    out[f'{scen}_mean'] = agg
    print(scen, len(es), 'cams', {k: round(v, 3) for k, v in agg.items()}, flush=True)
save_json(out, 'exp2_mtsc_summary.json')
"
step exp5b_s05 ./run_safe.sh 8G logs/exp5b_S05_all.log $E exp5b_pipeline_eval.py --val S02 --test S05 \
    --models clipreid_pt_c05 siglip2_reid clip_b16
for m in clipreid_pt_c05 siglip2_reid; do
  step "exp5c_$m" ./run_safe.sh 8G "logs/exp5c_${m}_all.log" $E exp5c_mtmc_cluster.py --val S02 --test S05 --model "$m"
  for mode in appearance+camera_pair_time appearance_only; do
    step "exp5d_${m}_$mode" ./run_safe.sh 6G "logs/exp5d_${m}_${mode}_all.log" $E exp5d_route_eval.py --model "$m" --mode "$mode"
  done
done
touch logs/rerun.part2_done
