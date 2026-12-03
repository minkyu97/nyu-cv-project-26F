# Reproduce the detector experiments

Run commands from `experiments/detector_comparison/`. Set `CITYFLOW_DATASET` to the extracted `dataset/AICity22_Track1_MTMC_Tracking` directory (absolute path if outside the repository). Use a fresh `cache/` output for a new benchmark; do not overwrite committed evidence before review.

## 1. Environment and checkpoints

```bash
uv sync --locked
mkdir -p cache/upstream cache/weights
export UPSTREAM="$PWD/cache/upstream"
export WEIGHTS="$PWD/cache/weights"
export RUN_DIR="$PWD/cache/benchmark"
uv run --locked python -c 'from pathlib import Path; from reproduce import weight_file; weight_file(Path("cache/weights"), "yolo26x")'
```

The Hugging Face adapters use pinned revisions; the YOLO checkpoint is verified by SHA-256. For the four author-native configurations (DEIMv2-S, ECDet-S/M and RT-DETRv4-M), prepare the additional pinned sources and dependencies:

```bash
git clone https://github.com/Intellindust-AI-Lab/DEIMv2.git "$UPSTREAM/deimv2"
git -C "$UPSTREAM/deimv2" checkout --detach f005f50ce565e63f6c298feccb51901a98c3d035
git clone https://github.com/Intellindust-AI-Lab/EdgeCrafter.git "$UPSTREAM/edgecrafter"
git -C "$UPSTREAM/edgecrafter" checkout --detach d8752b75c9beaecfcdd0e5cd207bae3b6946ae23
git clone https://github.com/AIMIA-PKU/RT-DETRv4.git "$UPSTREAM/rtdetrv4"
git -C "$UPSTREAM/rtdetrv4" checkout --detach 55fefaaed7efe2a5f72d0a18fd4e05965e35c292
export NATIVE_OVERLAY="$PWD/cache/native-overlay"
# Keep author-side dependencies isolated from the locked base environment.
uv pip install --python .venv/bin/python --target "$NATIVE_OVERLAY" --no-deps -r native-requirements.txt
export PYTHONPATH="$NATIVE_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
```

Download the [authors' RT-DETRv4-M checkpoint](https://drive.google.com/file/d/1O-YpP4X-quuOXbi96y2TKkztbjroP5mX/view) to `$WEIGHTS/rtdetrv4-m.pth`. Its checksum is enforced by the adapter. All other native weights are fetched from the pinned Hugging Face revisions on first use. The pinned overlay is supplemental; it does not change the original `uv.lock` or `.venv`.

On Linux without `libGL.so.1`, use the matching headless OpenCV wheel in an isolated overlay:

```bash
export HEADLESS_OVERLAY="$PWD/cache/headless"
uv pip install --python .venv/bin/python --target "$HEADLESS_OVERLAY" --no-deps opencv-python-headless==4.11.0.86
export PYTHONPATH="$HEADLESS_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
```

## 2. Primary benchmark

Single model (all ten-camera, 8,400-frame subset):

```bash
uv run --locked python benchmark.py --model rtdetrv2-r50 \
  --dataset "$CITYFLOW_DATASET" --upstream "$UPSTREAM" --weights "$WEIGHTS" \
  --out "$RUN_DIR/full/rtdetrv2-r50" --device cuda --dtype float16 --scope full
```

Hugging Face models need no local checkpoint paths; `--upstream` is required for the native adapters and `--weights` for the YOLO or RT-DETRv4-M checkpoint. Supported final configurations: `yolo26x`, `rtdetrv2-r50`, `dfine-x`, `yolo26x-o2o`, `rtdetrv2-r18`, `dfine-m`, `deimv2-native-s`, `ecdet-s`, `ecdet-m`, `rtdetrv4-m`. Run `--scope smoke` first for a 16-frame positive control. `--scope screen` uses four short 100-frame windows, not the full accuracy benchmark. For Apple Silicon use `PYTORCH_ENABLE_MPS_FALLBACK=1`, `--device mps`, and `--scope screen`.

On NYU Torch, after preparing the environment and files above, submit from the experiment directory. `benchmark.sbatch` runs a smoke check then full inference for each model, one GPU per array task. Use the appropriate account and partition. `NATIVE_OVERLAY`, `HEADLESS_OVERLAY`, `HF_HOME`, and `HF_HUB_OFFLINE` can be set by the caller; `PYTHON_BIN` defaults to the experiment `.venv/bin/python`.

```bash
sbatch --account="$TORCH_ACCOUNT" --array=0-9%2 benchmark.sbatch \
  "$CITYFLOW_DATASET" "$UPSTREAM" "$WEIGHTS" "$RUN_DIR"
```

Each model output has a `result.json` and one raw `.npy` detection array per camera. NMS and tracker timings are separate. NMS is selected on S02 and evaluated on S05. The committed evidence is under `results/benchmark/runs/{full,screen}/`, with one JSON file named for each model. Keep videos, checkpoints and `.npy` caches outside Git.

## 3. Full S02/S05 validation follow-up

Use the complete, untrimmed videos for all 23 S02/S05 cameras, their GT labels, and `cam_framenum/S02.txt` and `cam_framenum/S05.txt`. The earlier subset-only videos are insufficient. Verify the extracted files against the original ZIP member manifest (12.6 GB of input):

```bash
uv run --locked python compare_full_validation.py --verify-inputs "$CITYFLOW_DATASET"
```

Run a single shortlisted configuration or submit the four-model array on NYU Torch. The same prepared checkpoint paths, overlays and batch size apply as in Section 2. `full_validation.sbatch` runs a smoke test then `--scope full-validation` (81,954 frames per model, one GPU per task). The existing `--scope full` still means the original 8,400-frame subset.

```bash
uv run --locked python benchmark.py --model dfine-x \
  --dataset "$CITYFLOW_DATASET" --upstream "$UPSTREAM" --weights "$WEIGHTS" \
  --out "$RUN_DIR/full-validation/dfine-x" --scope full-validation --device cuda --dtype float16

sbatch --account="$TORCH_ACCOUNT" --array=0-3%4 full_validation.sbatch \
  "$CITYFLOW_DATASET" "$UPSTREAM" "$WEIGHTS" "$RUN_DIR"
```

If a full-validation inference job is interrupted, wait until that job is fully stopped, then rerun its command with `--resume` and the same output directory. The runner checks the saved configuration, windows, completed camera results and SHA-256 hashes before skipping completed cameras. Use a new output directory if any evaluation or model setting changes.

```bash
uv run --locked python benchmark.py --model rtdetrv4-m \
  --dataset "$CITYFLOW_DATASET" --upstream "$UPSTREAM" --weights "$WEIGHTS" \
  --out "$RUN_DIR/full-validation/rtdetrv4-m" --scope full-validation --device cuda --dtype float16 --resume
```

Verify the four committed reports and their generated comparison without running inference. For a fresh completed batch, write a separate comparison using the original subset as the baseline. Matching L40S/FP16/checkpoint configurations are required for a like-for-like speed comparison.

```bash
uv run --locked python compare_full_validation.py
uv run --locked python -m unittest test_full_validation.py
uv run --locked python compare_full_validation.py \
  --full-dir "$RUN_DIR/full-validation" --out "$RUN_DIR/full-validation-comparison" --update
```

See [full-validation results](results/full-validation/README.md), [dataset manifest](results/full-validation/dataset-manifest.json), and [run provenance](results/full-validation/provenance.json). Completed full-validation caches can also be re-scored using `--reuse-cache` with `--scope full-validation` (see next section).

## 4. Replay and verify

Re-score a completed raw-box cache without model inference or another download. The `result.json` and per-camera `.npy` files must be in the same source directory and match SHA-256. Replay does not claim detector FPS.

```bash
uv run --locked python benchmark.py --model deimv2-native-s \
  --dataset "$CITYFLOW_DATASET" --scope full --device cpu \
  --reuse-cache "$RUN_DIR/full/deimv2-native-s" --out "$RUN_DIR/replay/deimv2-native-s"

# Verify the checked-in full and screen JSONs and the canonical README table.
uv run --locked python summarize_results.py
```

To regenerate the canonical comparison after reviewing a fresh batch of completed reports, copy each model's `result.json` to the corresponding `results/benchmark/runs/<scope>/<model>.json`, then run `uv run --locked python summarize_results.py --update`. The script checks the ten-model set, frame counts and S02 selection. Compare raw results and update the narrative/figure if outcomes change.

## 5. Earlier reference and diagnostics

The original baseline reproduction is preserved separately. Its historical thresholds differ by detector, so do not rank models from that unbalanced configuration.

```bash
./run.sh --device cuda --out cache/reference.json
sbatch --account="$TORCH_ACCOUNT" --partition=l40s_public torch_shortlist.sbatch \
  "$PWD/.venv/bin/python" "$CITYFLOW_DATASET" "$RUN_DIR/reference"
```

Pass `--models`, `--camera S02/c008`, `--smoke` or `--nms-iou` to the original runner when isolating historical configurations. See [earlier NMS/error analysis](results/diagnostics/prior-analysis/report.md) and [localization audit](results/diagnostics/literature-review.md) for their separate replay commands. Use archived detector caches (or regenerate them); create separate new output paths under `cache/` so committed diagnostics stay intact.

## 6. Secondary tracker experiment

Use the same archived YOLO26x MPS FP16 raw detector cache across all tracker methods. The original results store its hashes. A five-, 15-, 30- or 45-frame gap removes all detections; evaluate the first matched post-gap ID within three frames.

```bash
uv run --locked python tracker_robustness.py --dataset "$CITYFLOW_DATASET" \
  --cache "$YOLO26X_CACHE" --out cache/tracker-gaps.json

# Optional author-native BoostTrack++ box-only replay:
git clone --no-checkout https://github.com/vukasin-stanojevic/BoostTrack.git "$BOOSTTRACK_DIR"
git -C "$BOOSTTRACK_DIR" checkout --detach fb5bfc3a8f067476565e753b3a73df4d757c9d03
git -C "$BOOSTTRACK_DIR" apply "$PWD/boosttrack-box-only.patch"
uv run --locked python tracker_robustness.py --dataset "$CITYFLOW_DATASET" \
  --cache "$YOLO26X_CACHE" --boosttrack-dir "$BOOSTTRACK_DIR" --out cache/tracker-gaps-boosttrack.json
```

## 7. W&B (optional)

Log completed reports offline. The logger groups experiments by scope and device; use `--group-suffix` for a distinct experiment label. Syncing requires an explicitly selected W&B project.

```bash
uv run --no-project --with wandb==0.31.0 python log_wandb.py \
  --dir "$WANDB_OFFLINE_DIR" results/benchmark/runs/full/*.json results/benchmark/runs/screen/*.json
```

The full-validation comparison logger additionally records subset IDF1/FPS, full IDF1/FPS, and the change in IDF1. Select the intended entity, project, group and output directory explicitly; use a new group for a new comparison. Change `offline` to `online` to upload directly after authentication.

```bash
uv run --no-project --with wandb==0.31.0 python compare_full_validation.py \
  --wandb offline --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" \
  --group detector-full-validation-reproduction --wandb-dir "$WANDB_OFFLINE_DIR"
```

[Results index](results/README.md) · [Experiment README](README.md).
