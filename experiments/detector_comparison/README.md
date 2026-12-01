# Detector comparison (§9.3.1)

Compare pretrained vehicle detectors on the same CityFlowV2 clips with BoT-SORT fixed. Use the [frozen reference metrics](results/reference-metrics.json) for the original baseline. The experiment runs in its own locked environment.

**Final results:** [10-model controlled benchmark](results/candidate-benchmark-20261130.md) · [S05 summary table](results/s05-comparison.md). NMS is selected independently for each detector using S02; S05 is the comparison split.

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

## NYU Torch detector shortlist

Run from this experiment directory after syncing the locked environment. The job evaluates YOLO26x, YOLO26m, RF-DETR S/M/B, DEIMv2-S, RT-DETRv2-R50 and D-FINE-X. Pass model names after the output directory to run a subset.

```bash
sbatch --account="$TORCH_ACCOUNT" --partition=l40s_public torch_shortlist.sbatch \
  "$PWD/.venv/bin/python" "$CITYFLOW_DATASET" "$DETECTOR_RUN_DIR"
```

The historical collection job runs the same 8,400 frames with FP16, batch size eight and `OMP_NUM_THREADS=1` on NVIDIA L40S. Its original thresholds differ by detector; do not use that unbalanced configuration to rank models. The subsequent [controlled NMS replay](results/detector-research-20261130.md) selects the threshold independently on S02 for every detector, and evaluates S05 without tuning on S05. Warm FPS in the archived replay comes from the original detector timing, before external NMS and tracking. The [final benchmark](results/candidate-benchmark-20261130.md) also reruns three reference models and seven additional models with fresh L40S timings under the same selection protocol.

| Archived detector | S02-selected NMS IoU | S02 IDF1 (selection) | S05 IDF1 (comparison) | Original warm FPS |
| --- | ---: | ---: | ---: | ---: |
| RT-DETRv2-R50 | 0.40 | 99.25% | 97.96% | 41.1 |
| D-FINE-X | 0.40 | 99.49% | 97.30% | 44.3 |
| RF-DETR-M | 0.40 | 99.08% | 97.13% | 20.2 |
| RF-DETR-S | 0.40 | 99.19% | 97.10% | 20.0 |
| RF-DETR-B | 0.60 | 99.06% | 96.71% | 20.1 |
| YOLO26x | 0.40 | 99.15% | 96.56% | 126.0 |
| YOLO26m | 0.40 | 99.17% | 95.84% | 144.5 |

The converted Transformers DEIMv2-S checkpoint matched no GT vehicle boxes above confidence 0.25 on this subset. A 100-frame FP32 CPU smoke run on S02/c009 also produced zero recall. The [author-native DEIMv2-S adapter](results/candidate-benchmark-20261130.md) resolves this failure; the converted checkpoint result is not evidence against DEIMv2 itself. [Full FP16 output](results/torch-shortlist/deimv2-s.json) · [FP32 smoke run](results/deimv2-fp32-smoke.json)

## Additional controlled tests — November 19

[Result tables, same-frame images, explanations and reproduction commands](results/analysis-20261119.md)

Sixteen configurations replay the same 8,400-frame L40S detection caches. The audit separates missed boxes, overlapping candidates and identity fragmentation, then tests matching-IoU sensitivity and longer tracker buffers. All 70 archived camera-level baseline scores reproduce exactly.

## Tracker recovery

```bash
uv run --locked tracker_robustness.py --dataset "$CITYFLOW_DATASET" \
  --cache "$YOLO26X_CACHE" --out results/torch-tracker-gaps.json
```

Use a detector runner cache with a single YOLO26x profile for all ten cameras. The Torch run replayed the archived YOLO26x FP16 MPS boxes, identified by SHA-256 in the [tracker report](results/torch-tracker-gaps-boosttrack.json). On a headless Linux node without `libGL.so.1`, use the same OpenCV release as a headless wheel in an isolated overlay.

```bash
uv pip install --target "$HEADLESS_OVERLAY" --no-deps opencv-python-headless==4.11.0.86
PYTHONPATH="$HEADLESS_OVERLAY" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python tracker_robustness.py --dataset "$CITYFLOW_DATASET" \
  --cache "$YOLO26X_CACHE" --out results/torch-tracker-gaps.json
```

All trackers receive the same boxes. The recovery test removes every box for 5, 15, 30 or 45 frames at fixed windows spaced 100 frames apart. Eligible vehicles are annotated throughout the longest window. Match predictions to GT at IoU ≥ 0.30 and check whether the original track ID is the first matched ID within three frames after detections resume. The denominator is the number of eligible vehicles tracked immediately before the gap. Clean IDF1 uses all cached boxes. CPU time measures the replay and tracker on those clean inputs. The box-only replay supplies no image for appearance embeddings or camera motion compensation.

To add the [authors' BoostTrack++](https://github.com/vukasin-stanojevic/BoostTrack), check out the pinned revision in a separate directory. The patch makes the upstream ReID import conditional, so the same locked environment can run the box-only tracker. The runner uses the upstream confidence-boosting options, a detection threshold of 0.60 and a 30-frame max age.

```bash
git clone --no-checkout https://github.com/vukasin-stanojevic/BoostTrack.git "$BOOSTTRACK_DIR"
git -C "$BOOSTTRACK_DIR" checkout --detach fb5bfc3a8f067476565e753b3a73df4d757c9d03
git -C "$BOOSTTRACK_DIR" apply "$PWD/boosttrack-box-only.patch"
uv run --locked tracker_robustness.py --dataset "$CITYFLOW_DATASET" \
  --cache "$YOLO26X_CACHE" --boosttrack-dir "$BOOSTTRACK_DIR" \
  --out results/torch-tracker-gaps-boosttrack.json
```

| Tracker | S02 IDF1 | S05 IDF1 | CPU ms/frame | S05 5 frames | S05 15 frames | S05 30 frames | S05 45 frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BoT-SORT (buffer 30) | 98.29% | 94.58% | 0.89 | 66/66 | 59/66 | 35/66 | 0/66 |
| BoT-SORT (buffer 60) | 98.29% | 94.57% | 0.91 | 66/66 | 59/66 | 35/66 | 15/66 |
| TrackTrack (buffer 30) | 98.29% | 93.81% | 1.06 | 63/66 | 48/66 | 12/66 | 0/66 |
| BoostTrack++ (max age 30) | 93.89% | 89.53% | 1.40 | 60/64 | 48/64 | 26/64 | 0/64 |

The CPU benchmark ran on an Intel Xeon Platinum 8592+. Across S02 and S05, buffer 60 recovered 24 of 77 IDs after 45 dropped frames. In S05, BoostTrack++ had 66 eligible GT cases, two of which had no matched track before the gap. Its three-hit confirmation can delay emission after the gap; the three-frame lookahead makes the measured recovery rate a window-dependent lower bound for BoostTrack++. The longest tested gap produced missing-after cases rather than confirmed different-ID recoveries. The report includes counts for different IDs, missing tracks and all eligible GT cases.

## W&B runs

```bash
uv run --no-project --with wandb==0.31.0 python log_wandb.py \
  --dir "$WANDB_OFFLINE_DIR" results/torch-tracker-gaps-boosttrack.json "$DETECTOR_RUN_DIR"/*.json
```

The logger writes one offline run per configuration, grouped as `tracker-gap` and `detector-shortlist`. The offline files can be synced to an explicitly selected W&B entity and project with `wandb sync`.

## Code and protocol

- [`detect.py`](detect.py) reads vehicle boxes (COCO car, bus, truck) in `frame, x, y, width, height, confidence, class` format, measures per-camera throughput, supports MPS and checks that there is one detector output per frame.
- [`evaluate.py`](evaluate.py) applies external class-agnostic NMS, runs fixed BoT-SORT per camera, computes GT-masked IDF1 with an IoU threshold of 0.30, and reports detection recall and detections per video frame.
- [`reproduce.py`](reproduce.py) pins weights, runs the camera subsets and manages the content-based detection cache. It records deltas against the [frozen original metrics](results/reference-metrics.json) for compatible settings.
- [`analyze_errors.py`](analyze_errors.py) replays cached boxes with controlled NMS, evaluator-IoU and tracker-buffer changes, and records camera-level error counts and input hashes.
- [`probe_runtime.py`](probe_runtime.py) measures CPU preprocessing, probes DEIMv2 conversion settings and tests BoostTrack output-confirmation delay on a controlled dropout.
- DETR models use external hard NMS at IoU 0.60 by default. BoT-SORT settings are fixed. IDF1 and recall are averaged over the cameras in each scene. Detector FPS includes decode, inference and detector post-processing. The historical detector-plus-tracker FPS uses the summed stage times.

## Results

The five-model NVIDIA L40S reproduction was within 0.08 percentage points of the original IDF1. S05 IDF1 was 94.61% for YOLO26x, 96.89% for D-FINE-X and 96.73% for RF-DETR-B. [Full original comparison](results/l40s-fp16.json)

| MPS FP16 detector | S02 IDF1 | S05 IDF1 | Detector FPS | Detector + BoT-SORT FPS |
| --- | ---: | ---: | ---: | ---: |
| YOLO26x | 98.29% | 94.58% | 16.50 | 16.14 |
| RT-DETRv2-R50, hard NMS 0.60 | 97.11% | 96.55% | 7.54 | 7.46 |

On c008, RT-DETRv2 kept the main vehicle's ID across all 471 annotated frames. Extra overlapping track boxes accounted for most of the score drop. Hard NMS 0.40 raised c008 IDF1 from 91.55% to 99.60% and S05 from 96.55% to 97.95%. The November 19 audit identifies a real unannotated rear vehicle among those overlapping boxes and shows that much of the c008 gain depends on the evaluator's GT-overlap mask. [Full MPS timing](results/full-rtdetrv2-mps.json) · [c008 audit and NMS sweep](results/c008-audit.json) · [Evaluator sensitivity](results/analysis-20261119.md)

Historical results for the 200-frame preview, Soft-NMS and tracker-threshold trials are retained as exploratory records, not the final controlled comparison. [Preview](results/preview-rtdetrv2-mps.json) · [Post-processing trials](results/postprocess-sweep.json)

## New pretrained detector candidates (November 30)

[Candidate results](results/candidate-benchmark-20261130.md) · [Research and full-subset baselines](results/detector-research-20261130.md).
`candidate_benchmark.py` runs three previously benchmarked references plus seven
new detector configurations. The original tracker and evaluator are unchanged.
Select external class-agnostic NMS (none, 0.40, or 0.60) by S02 camera-macro IDF1,
then report S05. `--scope screen` evaluates four predeclared 100-frame windows;
`--scope full` evaluates the original ten-camera, 8,400-frame subset. `--scope smoke`
is a 16-frame positive-control check, not a benchmark.

```bash
uv sync --locked
mkdir -p cache/upstream cache/weights
# Fetch author implementations at the exact commits used by the native adapter.
git clone https://github.com/Intellindust-AI-Lab/DEIMv2.git cache/upstream/deimv2
git -C cache/upstream/deimv2 checkout f005f50ce565e63f6c298feccb51901a98c3d035
git clone https://github.com/Intellindust-AI-Lab/EdgeCrafter.git cache/upstream/edgecrafter
git -C cache/upstream/edgecrafter checkout d8752b75c9beaecfcdd0e5cd207bae3b6946ae23
git clone https://github.com/AIMIA-PKU/RT-DETRv4.git cache/upstream/rtdetrv4
git -C cache/upstream/rtdetrv4 checkout 55fefaaed7efe2a5f72d0a18fd4e05965e35c292
# Isolated author dependencies: preserve the original project's locked packages.
uv pip install --python .venv/bin/python --target cache/native-overlay --no-deps \
  -r native-candidate-requirements.txt
# Download and checksum-verify the pinned YOLO26x checkpoint.
uv run --locked python -c 'from pathlib import Path; from reproduce import weight_file; weight_file(Path("cache/weights"), "yolo26x")'
# Download the authors' RT-DETRv4-M checkpoint (see linked model zoo below)
# as cache/weights/rtdetrv4-m.pth. The adapter verifies its SHA-256.
# All other checkpoints are fetched by pinned Hugging Face revisions in the script.
PYTHONPATH="$PWD/cache/native-overlay" uv run --locked python candidate_benchmark.py \
  --model deimv2-native-s --dataset "$CITYFLOW_DATASET" --upstream "$PWD/cache/upstream" \
  --weights "$PWD/cache/weights" --out results/candidates/deimv2-native-s \
  --device cuda --dtype float16 --scope full
```

[RT-DETRv4-M author checkpoint](https://drive.google.com/file/d/1O-YpP4X-quuOXbi96y2TKkztbjroP5mX/view).

`--model` accepts `yolo26x`, `yolo26x-o2o`, `rtdetrv2-r18`, `rtdetrv2-r50`,
`dfine-m`, `dfine-x`, `deimv2-native-s`, `ecdet-s`, `ecdet-m`, and `rtdetrv4-m`.
For Apple Silicon, use `PYTORCH_ENABLE_MPS_FALLBACK=1`, `--device mps`,
and `--scope screen`. For NYU Torch, `candidate_full.sbatch` expects the staged
runtime/data/cache layout (`run` and `root` arguments). Save each `result.json`
and raw `.npy` detection cache; the latter contains frame-relative indices.
Warm detector FPS excludes the first four batches of each camera, external NMS,
and tracking, which are reported separately. In W&B, the candidate logger groups
screen and full runs by device so different scopes/hardware are not pooled.

Re-score a completed model's raw boxes without downloading or running its model:

```bash
uv run --locked python candidate_benchmark.py --model deimv2-native-s \
  --dataset "$CITYFLOW_DATASET" --scope full --device cpu \
  --reuse-cache "$CANDIDATE_CACHE/deimv2-native-s" --out results/replay-deimv2-s
```

Replay checks the model, clip scope, frame windows and SHA-256 of every cached
box array. It does not report detector FPS because inference is not repeated.
