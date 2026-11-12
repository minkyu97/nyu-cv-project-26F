# Detector comparison (§9.3.1)

Compare the original five detectors on the same CityFlowV2 clips with BoT-SORT fixed. The optional RT-DETRv2-R50 comparison uses the same clips. The experiment runs in its own locked environment. [Original detector report](https://github.com/minkyu97/nyu-cv-project-26F/blob/f38b08f1c3fde08a8684129b99eee6343d97b733/experiments/REPORT.md)

## Run

```bash
cd experiments/detector_comparison
uv sync --locked
./run.sh --device cuda --out results/cuda-fp16.json
```

Set `CITYFLOW_DATASET` to the absolute dataset path if it is outside the team layout. The default run uses FP16, batch size eight, frames 1–600 for four S02 cameras and frames 1–1,000 for six S05 cameras. Weights are pinned and downloaded on first use.

```bash
# Quick run from the original video on Apple Silicon.
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --smoke --models yolo26x

# Repeat the 8,400-frame YOLO26x versus RT-DETRv2 comparison with a fresh cache.
mkdir -p cache
bench=$(mktemp -d "$PWD/cache/rtdetrv2.XXXXXX")
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --models yolo26x rtdetrv2-r50 \
  --cache "$bench" --out "$bench/result.json"

# Evaluate the same cached RT-DETRv2 boxes with the S02-selected hard NMS.
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --models rtdetrv2-r50 --nms-iou 0.40 \
  --cache "$bench" --out "$bench/nms040.json"
```

Pass `--camera S02/c008` to isolate that camera. Use the same device, precision, batch size and input scope when reusing a detection cache. Start a fresh cache for a new speed measurement.

## Code and protocol

- [`detect.py`](detect.py) adapts `alt1_detect_cache.py`. It preserves the vehicle classes, box format and per-camera throughput, adds MPS support and checks that there is one detector output per frame.
- [`evaluate.py`](evaluate.py) keeps the relevant BoT-SORT and GT-masked IDF1 logic from `alt2_track_offline.py`, `arch_lib.py` and `common.py`. It also reports detection recall and detections per video frame.
- [`reproduce.py`](reproduce.py) pins weights, runs the camera subsets and manages the content-based detection cache. It records deltas against the [frozen original metrics](results/reference-metrics.json) for compatible settings.
- DETR models use external hard NMS at IoU 0.60 by default. BoT-SORT settings are fixed. IDF1 and recall are averaged over the cameras in each scene. Detector FPS includes decode, inference and detector post-processing. The historical detector-plus-tracker FPS uses the summed stage times.

## Results

The five-model NVIDIA L40S reproduction was within 0.08 percentage points of the original IDF1. S05 IDF1 was 94.61% for YOLO26x, 96.89% for D-FINE-X and 96.73% for RF-DETR-B. [Full original comparison](results/l40s-fp16.json)

| MPS FP16 detector | S02 IDF1 | S05 IDF1 | Detector FPS | Detector + BoT-SORT FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLO26x | 98.29% | 94.58% | 16.50 | 16.14 |
| RT-DETRv2-R50, hard NMS 0.60 | 97.11% | 96.55% | 7.54 | 7.46 |

On c008, RT-DETRv2 kept the main vehicle's ID across all 471 annotated frames. Extra overlapping track boxes accounted for most of the score drop. Hard NMS 0.40 raised c008 IDF1 from 91.55% to 99.60% and S05 from 96.55% to 97.95%. [Full MPS timing](results/full-rtdetrv2-mps.json) · [c008 audit and NMS sweep](results/c008-audit.json)

Historical results for the 200-frame preview, Soft-NMS and tracker-threshold trials are retained. Their code and commands are in commits `d7dfbbf` and `ab60977`. [Preview](results/preview-rtdetrv2-mps.json) · [Post-processing trials](results/postprocess-sweep.json)
