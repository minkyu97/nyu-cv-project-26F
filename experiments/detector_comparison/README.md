# Detector comparison (§9.3.1)

Run YOLO26x, YOLO26m, RT-DETR-x, D-FINE-X and RF-DETR-B on the same CityFlowV2 clips. Feed each detector's boxes to the original offline BoT-SORT adapter. Use the original GT-masked IDF1 evaluator.

## Run

The shell script runs the locked Python environment from this experiment directory. Its defaults use the team dataset layout and write to `cache/detector-results.json`. Set `CITYFLOW_DATASET` to the absolute dataset path if the data is elsewhere. On Apple Silicon, start with the 100-frame smoke run.

```bash
cd experiments/detector_comparison
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --smoke
```

For the full benchmark on an NVIDIA GPU, run this command from the same directory.

```bash
./run.sh --device cuda --dtype float16 --batch-size 8 --out results/cuda-fp16.json
```

The first run fetches the pinned public detector weights. Use `--models yolo26x` to select a single detector. For the full benchmark on Apple Silicon, omit `--smoke` and choose a separate output filename. Use a fresh `--cache` directory for a new speed measurement. All command options also work when invoking `reproduce.py` directly with `uv run --locked`.

Run the RT-DETRv2-R50 comparison on the same ten cameras with a shorter window per camera.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --models rtdetrv2-r50 yolo26x \
  --frame-limit 200 --out cache/rtdetrv2-preview.json
```

[RT-DETRv2-R50](https://huggingface.co/PekingU/rtdetr_v2_r50vd) is an optional pinned checkpoint. The default run covers the five original detectors. Original deltas are emitted for the original model and frame combinations.

For a fresh run of the full 8,400-frame comparison, use a new cache directory.

```bash
mkdir -p cache
benchmark_cache=$(mktemp -d "$PWD/cache/rtdetrv2-full.XXXXXX")
PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  ./run.sh --device mps --dtype float16 --batch-size 8 --models yolo26x rtdetrv2-r50 \
  --cache "$benchmark_cache" --out "$benchmark_cache/result.json"
```

## Code and reference

The experiment is adapted from commit [`f38b08f`](https://github.com/minkyu97/nyu-cv-project-26F/tree/f38b08f1c3fde08a8684129b99eee6343d97b733).

- [`reproduce.py`](reproduce.py) chooses the camera and frame subset, verifies the model weights, manages the detection cache and writes the comparison JSON.
- [`detect.py`](detect.py) adapts `alt1_detect_cache.py` and the video reader from `common.py`. It supports MPS and CUDA, loads pinned checkpoints or model revisions, checks that every input frame has a detector output and writes the original NumPy box format.
- [`evaluate.py`](evaluate.py) adapts `alt2_track_offline.py`, the BoT-SORT adapter from `arch_lib.py` and the GT-masked evaluator from `common.py`. It keeps the reference NMS and IDF1 protocol, reports per-camera metrics and adds the rate per evaluated video frame.
- [`results/reference-metrics.json`](results/reference-metrics.json) records the exact baseline metrics selected from the two result files named in that JSON. The runner reads those values locally.

## Protocol

- S02 uses c006, c007, c008 and c009 at frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033 at frames 1–1000. This is the subset in the original detector comparison.
- Keep car, bus and truck detections at confidence 0.10 for BoT-SORT. Apply per-frame, class-agnostic NMS at IoU 0.60 to the DETR variants, as in the original. Reset BoT-SORT for every camera.
- Compute detection recall at confidence 0.25 and IoU 0.30. `dets_per_video_frame@0.25` divides the detection count by all evaluated video frames. `dets_per_frame@0.25` uses the original denominator of frames with a GT annotation so the original and rerun can be compared directly. GT-masked IDF1 counts boxes overlapping annotated vehicles. Average each metric across cameras within a scenario.
- Record per-camera detector throughput after 32 warm-up frames at batch size eight. This includes decode, inference and detector post-processing. It excludes offline NMS and tracking. Interpret FPS within the same hardware and run conditions.
- Compare the same-scope runs with `alt2_det_tracker_grid.json` for YOLO and `alt2_det_tracker_grid_nms.json` for the DETR variants. The result JSON carries the original, observed and delta values.

Detection cache keys include the input video hashes, model revisions, inference settings, detector code and locked environment. The new code hash requires one fresh inference pass when moving from the patch-based runner. Cached detections and model weights are local run inputs. Commit only the scripts, environment lock and aggregate metrics.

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

When moving from the patch-based runner to the local scripts, fresh MPS runs on 100 frames each from S02 c009 and S05 c020 produced identical detection files, tracks and quality metrics for all five models. Replaying the 8,400 saved YOLO26x frames also matched the previous tracks and scores across all ten cameras.

[Full L40S metrics and per-camera results](results/l40s-fp16.json) · [MPS smoke results](results/smoke-mps.json) · [MPS YOLO26x cross-check](results/yolo26x-mps-fp16.json)

### RT-DETRv2-R50 preview

Both models ran fresh on MPS FP16 with 200 frames per camera, using the same ten cameras and BoT-SORT settings. The rates below are averaged across cameras within each scene.

| Model | S02 IDF1 | S05 IDF1 | S05 detection recall |
| --- | ---: | ---: | ---: |
| YOLO26x | 98.83% | 95.61% | 99.01% |
| RT-DETRv2-R50 + NMS | 99.65% | 99.34% | 99.93% |

This preview covers 2,000 frames per model. [Preview results](results/preview-rtdetrv2-mps.json)

### RT-DETRv2-R50 full comparison

Each model processed 8,400 CityFlowV2 validation frames across the same ten cameras on one Apple M1 Pro (MPS, FP16, batch size eight). IDF1 is the mean of GT-masked within-camera scores for each scenario.

| Model | S02 IDF1 | S05 IDF1 | Detector FPS | Detector + BoT-SORT FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLO26x | 98.29% | 94.58% | 16.50 | 16.14 |
| RT-DETRv2-R50 + NMS | 97.11% | 96.55% | 7.54 | 7.46 |

RT-DETRv2-R50 changed IDF1 by -1.18 percentage points on S02 and +1.97 on S05. The S02 decrease came from c008, where IDF1 fell from 99.28% to 91.55%. S05 detection recall rose from 99.46% to 99.86%. YOLO26x delivered 2.16 times the combined throughput on this Mac.

YOLO26x and RT-DETRv2-R50 ran in sequence with their native inference preprocessing. Detector FPS divides the summed post-warm-up frame count by the summed times after the first 32 frames of each camera. The combined FPS divides 8,400 by the sum of full detector time and offline tracking time. Tracking time includes loading the cached boxes, the reference NMS for RT-DETRv2-R50 and BoT-SORT. Per-camera tracking time is the median of two passes in reverse model order. Model loading and ground-truth scoring are outside the timed stages.

[Full results with per-camera scores and timings](results/full-rtdetrv2-mps.json)

### S02/c008 diagnosis

The 600 frames contain 1,377 annotated vehicle boxes. Both detectors were evaluated on exactly the same frames.

| Model | Detection recall at 0.25 | Tracker misses | ID switches | Extra boxes in GT mask | IDF1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26x | 99.78% | 2 | 1 | 16 | 99.28% |
| RT-DETRv2-R50 + NMS 0.60 | 100.00% | 0 | 2 | 252 | 91.55% |

Both models kept one ID for GT 124 on all 471 annotated frames. RT-DETRv2-R50 produced 243 of its 252 extra boxes near GT 124, mostly from parallel track IDs 540 and 723. In frames 301, 447 and 587, the additional box overlaps the annotated front SUV and part of the occluded vehicle behind it. The evaluator permits one match per annotation and counts each unmatched box within its GT-overlap mask as a false positive. That count does not identify which physical vehicle the additional box was intended to cover.

Selecting the NMS threshold on all four S02 cameras chose 0.40 from 0.60, 0.55, 0.50, 0.45, 0.40 and 0.30. Applying that threshold to the frozen S05 clips gave the following results.

| Metric | NMS 0.60 | NMS 0.40 |
| --- | ---: | ---: |
| c008 IDF1 | 91.55% | 99.60% |
| c008 extra boxes in GT mask | 252 | 9 |
| S02 IDF1 | 97.11% | 99.23% |
| S05 IDF1 | 96.55% | 97.95% |
| S05 detection recall at 0.25 | 99.86% | 99.83% |

The more aggressive NMS reduced some annotated detections on S02 and S05. Keep 0.60 as the reference protocol and use `--nms-iou 0.40` to run the candidate with the same detector cache.

Reproduce just c008 from video and generate a same-frame contact sheet.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --camera S02/c008 \
  --models yolo26x rtdetrv2-r50 --cache cache/c008 --out cache/c008-run.json
uv run --locked python diagnose.py --cache cache/c008 \
  --out cache/c008-audit.json --image cache/c008-side-by-side.png
uv run --locked python -m unittest -v
```

To reproduce threshold selection, point `diagnose.py --sweep-nms` at the fresh full-benchmark cache from the command above. A new c008 inference pass reproduced both cached detection files byte for byte and the audit matched exactly. The standard runner matched the previous 0.60 scores and reproduced the 0.40 sweep results on all ten cameras.

[Frame-level audit and full NMS sweep](results/c008-audit.json)

### Additional RT-DETRv2 post-processing

Test Gaussian Soft-NMS and the BoT-SORT score required to start a new track on the same cached 8,400 detector frames. Soft-NMS decays scores when boxes overlap and drops scores below 0.10. The new-track experiment keeps hard NMS at 0.40. Select the best setting within each family by mean camera IDF1 on S02 and evaluate it unchanged on S05. [Soft-NMS paper](https://arxiv.org/abs/1704.04503)

| Method | S02 IDF1 | S05 IDF1 | S05 detection recall at 0.25 |
| --- | ---: | ---: | ---: |
| Hard NMS 0.40, new-track score 0.25 | 99.23% | 97.95% | 99.83% |
| Gaussian Soft-NMS, sigma 0.30 | 99.17% | 96.96% | 99.83% |
| Hard NMS 0.40, new-track score 0.45 | 99.20% | 98.02% | 99.83% |

Hard NMS 0.40 with the stock tracker had the highest S02 IDF1. The 0.45 new-track score raised S05 IDF1 by 0.07 percentage points and produced one more unmatched annotation. Its c008 extra-box count fell from nine to seven. The results support the simpler 0.40 setup selected on S02.

Use the full-benchmark cache from the earlier command to reproduce selection, or run the optional settings through the standard runner.

```bash
uv run --locked python diagnose.py --cache "$benchmark_cache" \
  --sweep-postprocess --out cache/postprocess-sweep.json
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --models rtdetrv2-r50 \
  --cache "$benchmark_cache" --soft-nms-sigma 0.30 --out cache/soft-nms.json
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --device mps --models rtdetrv2-r50 \
  --cache "$benchmark_cache" --nms-iou 0.40 --new-track-thresh 0.45 --out cache/higher-track-score.json
```

[All S02 trials, S05 results and detection fingerprints](results/postprocess-sweep.json)
