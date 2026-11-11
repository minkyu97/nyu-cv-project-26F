# Detector comparison (§9.3.1)

Run YOLO26x, YOLO26m, RT-DETR-x, D-FINE-X and RF-DETR-B on the same CityFlowV2 clips. Feed each detector's boxes to the original offline BoT-SORT adapter. Use the original GT-masked IDF1 evaluator.

## Run

From the repository root on this branch, create a separate checkout for the original experiment helpers and result JSONs.

```bash
git fetch origin poc/sam-and-yolo-pipeline
git worktree add --detach ../minkyu-reference f38b08f1c3fde08a8684129b99eee6343d97b733
SOURCE="$(cd ../minkyu-reference && pwd)"
DATASET="$PWD/dataset/AICity22_Track1_MTMC_Tracking"

cd experiments/detector_comparison
uv sync --locked
uv run --locked python reproduce.py --source "$SOURCE" --dataset "$DATASET" \
  --device cuda --dtype float16 --batch-size 8 --out results/cuda-fp16.json
```

Set `DATASET` to your extracted CityFlowV2 Track 1 directory if it is elsewhere. The first run fetches the pinned public detector weights. Use `--smoke` for the first 100 frames of S02 c009 or `--models` to rerun selected detectors. On Apple Silicon, use `PYTORCH_ENABLE_MPS_FALLBACK=1` with `--device mps`. Use a fresh `--cache` directory for a new speed measurement or a different data copy.

The runner calls the reference `alt1_detect_cache.py` and `alt2_track_offline.py`. It applies `compat.patch` to a temporary copy to select the device, pin the model revisions and expose per-camera metrics. It stores completed detections in the reference NumPy format and writes the same comparison JSON.

## Protocol

- S02 uses c006, c007, c008 and c009 at frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033 at frames 1–1000. This is the subset in the original detector comparison.
- Keep car, bus and truck detections at confidence 0.10 for BoT-SORT. Apply per-frame, class-agnostic NMS at IoU 0.60 to the DETR variants, as in the original. Reset BoT-SORT for every camera.
- Compute detection recall at confidence 0.25 and IoU 0.30. `dets_per_video_frame@0.25` divides the detection count by all evaluated video frames. `dets_per_frame@0.25` uses the original denominator of frames with a GT annotation so the original and rerun can be compared directly. GT-masked IDF1 counts boxes overlapping annotated vehicles. Average each metric across cameras within a scenario.
- Record per-camera detector throughput after 32 warm-up frames at batch size eight. This includes decode, inference and detector post-processing. It excludes offline NMS and tracking. Interpret FPS within the same hardware and run conditions.
- Compare the same-scope runs with `alt2_det_tracker_grid.json` for YOLO and `alt2_det_tracker_grid_nms.json` for the DETR variants. The result JSON carries the original, observed and delta values.

Detection cache keys include the input video hashes, model revisions, inference settings and locked environment. The updated cache key requires one fresh inference pass. Cached detections and model weights are local run inputs. Commit only the scripts, environment lock and aggregate metrics.

## Reproduction results

The NVIDIA L40S run used FP16 and batch size eight. Each detector processed 8,400 frames across the ten cameras. The staged video prefixes matched all 8,400 decoded frame checksums from the source videos.

| Detector | S02 IDF1, original → rerun | S05 IDF1, original → rerun | S02 c009 FPS, original → L40S |
| --- | ---: | ---: | ---: |
| YOLO26x | 98.36% → 98.36% | 94.60% → 94.61% | 83.2 → 128.7 |
| YOLO26m | 97.80% → 97.80% | 93.77% → 93.76% | 87.8 → 159.0 |
| RT-DETR-x + NMS | 99.03% → 98.99% | 95.46% → 95.48% | 53.4 → 104.4 |
| D-FINE-X + NMS | 99.07% → 99.10% | 96.89% → 96.89% | 24.6 → 63.1 |
| RF-DETR-B + NMS | 98.98% → 99.03% | 96.81% → 96.73% | 30.7 → 96.9 |

The largest IDF1 difference across both scenarios was 0.08 percentage points. On S05, D-FINE-X and RF-DETR-B gave 2.28 and 2.12 points higher IDF1 than YOLO26x. In the L40S c009 measurement, YOLO26x processed 2.04× as many frames per second as D-FINE-X and 1.33× as many as RF-DETR-B. The two FPS columns were measured on different hardware.

A separate MPS smoke test ran all five detectors on S02 c009 frames 1–100. Feeding those same detections to the original evaluator reproduced all 15 metric values. The complete MPS YOLO26x run measured 94.58% S05 IDF1.

[Full L40S metrics and per-camera results](results/l40s-fp16.json) · [MPS smoke results](results/smoke-mps.json) · [MPS YOLO26x cross-check](results/yolo26x-mps-fp16.json)
