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

## Protocol

- S02 uses c006, c007, c008 and c009 at frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033 at frames 1–1000. This is the subset in the original detector comparison.
- Keep car, bus and truck detections at confidence 0.10 for BoT-SORT. Apply per-frame, class-agnostic NMS at IoU 0.60 to the DETR variants, as in the original. Reset BoT-SORT for every camera.
- Compute detection recall at confidence 0.25 and IoU 0.30. For parity with the original denominator, detections per frame divides by the number of frames with a GT annotation. GT-masked IDF1 counts boxes overlapping annotated vehicles. Average each metric across cameras within a scenario.
- Record per-camera detector throughput after 32 warm-up frames at batch size eight. This includes decode, inference and detector post-processing. It excludes offline NMS and tracking. Interpret FPS within the same hardware and run conditions.
- Compare the same-scope runs with `alt2_det_tracker_grid.json` for YOLO and `alt2_det_tracker_grid_nms.json` for the DETR variants. The result JSON carries the original, observed and delta values.

Cached detections and model weights are local run inputs. Commit only the scripts, environment lock and aggregate metrics.
