# Travel-time priors (§9.3.6)

This experiment tests whether camera-pair travel-time information improves cross-camera vehicle retrieval on CityFlowV2 (AI City Challenge 2022 Track 1). It compares three conditions on the same embeddings, queries and gallery:

| Condition | Score |
| --- | --- |
| `none` | Cosine similarity of tracklet embeddings |
| `range` | Cosine; candidates outside the camera-pair travel-time range learned from S04 GT get −10 (pushed down, not removed) |
| `kde` | Cosine + λ · log KDE density of the camera-pair travel time (KDE and λ from S04 only) |

The method follows `alt4_matching.py` (block C6), `common.py` and `exp4a`/`exp5a` at commit `f38b08f1c3fde08a8684129b99eee6343d97b733` (branch `poc/sam-and-yolo-pipeline`). Following the team meeting, it is not an exact reproduction: it uses a different model and a smaller evaluation set.

Full analysis: [`results/report.md`](results/report.md).

## Results (SigLIP2-B, S05 GT tracklets, priors from S04)

| Scope | Condition | Rank-1 | Recall@5 | mAP | ΔmAP vs None | query-level CI | vehicle-level CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small: 6 cameras, frames 1–1000 (96 queries, 46 vehicles) | None | **0.521** | **0.792** | **0.631** | – | – | – |
| small | Range | 0.354 | 0.510 | 0.446 | −0.185 | [−0.296, −0.078] | [−0.335, −0.046] |
| small | KDE (λ = 0.01) | 0.417 | 0.635 | 0.503 | −0.129 | [−0.198, −0.063] | [−0.217, −0.044] |
| **full: 19 cameras, all frames (1,779 queries, 337 vehicles)** | None | 0.617 | 0.781 | 0.407 | – | – | – |
| **full** | Range | **0.696** | **0.856** | **0.476** | **+0.069** | [+0.054, +0.084] | **[+0.037, +0.103]** |
| **full** | KDE (λ = 0.01) | 0.592 | 0.792 | 0.428 | +0.021 | [+0.011, +0.031] | [+0.002, +0.041] |

Both intervals are 95% paired bootstrap intervals (2,000 resamples, seed 0) around the same query-mean Δ. They differ in the resampling unit.

- **Query-level** (`dmAP_lo/hi`, `ci_unit = query`) resamples queries. It is too narrow, because one vehicle gives one query per camera it appears in.
- **Vehicle-level** (`dmAP_vehicle_lo/hi`) resamples GT vehicle IDs and takes all of each drawn vehicle's queries. Range and KDE use the same draws against None. The CSV and JSON also hold the ΔRank-1 intervals for both units.

Findings:

- **Full S05:** Range improves every metric, and the vehicle-level intervals for ΔRank-1 and ΔmAP exclude zero. KDE raises mAP slightly. Its Rank-1 change (−0.025) is not distinguishable from zero at the vehicle level, [−0.054, +0.003].
- **Small subset:** both priors lower mAP.
- **Range ranks down, it does not remove.** It changes 91.0% of candidate scores on full S05, including 38.6% of correct matches. On the small subset it changes 75.9%, including 46.3% of correct matches.
- **Settings are frozen.** All settings, including λ, were fixed on S04 before any S05 result.

The report separates verified facts from inferences, including:

- how reliable the range is as a function of the number of S04 examples;
- the travel-direction mismatch between S04 and S05.

## Data split and protocol

- **Prior training: S04 GT** (71 vehicles). It shares cameras with S05 but covers a different time period and different vehicles. λ is tuned on S04 only: the KDE is fitted on half of the vehicles and mAP measured on the other half. No S05 label is used to choose any setting.
- **Evaluation: S05.** Track → track retrieval: every labelled tracklet with a correct match in another camera is a query; the gallery is every tracklet of the other cameras. Metrics are Rank-1, Recall@5 and mAP, plus paired bootstrap intervals for the difference from `none`.
- **Camera mapping.** S04 and S05 use the same IDs for the same cameras (c016–c029, c033–c036), so pair priors apply by ID. S05/c010 is not in S04. Its pairs, and any pair with no S04 example, use the source fallbacks: the global 99th-percentile gap window (148.8 s) for Range, and an exponential in the temporal gap for KDE.
- **Time.** Synchronized time = `cam_timestamp` offset + (frame − 1) / FPS, with FPS = 10 (8 for S03/c015). Travel time is the difference of tracklet centre times. `tracklets.py check` verifies this against the videos.

| Evaluation set | Type | Status |
| --- | --- | --- |
| `S05_gt_f1000` | GT-based, **small** scope: S05 GT tracklets, cameras c010/c016/c020/c025/c029/c033, frames 1–1000 | **Evaluated** (SigLIP2-B) |
| `S05_gt` | GT-based, **full** scope: all 19 S05 cameras, all frames | **Evaluated** (SigLIP2-B); built without saving crops |
| `S05_botsort_f1000` | Predicted-track-based: BoT-SORT tracklets from §9.3.2 on the same subset, filtered and GT-labelled as in `exp5a` | Built and embedded locally; evaluation deferred |

## Setup

```bash
cd experiments/travel_time
uv sync --locked
```

The environment is Python 3.12, torch (MPS on Apple Silicon, otherwise CPU), transformers, OpenCV, NumPy 1.26 and SciPy. Model weights download from Hugging Face on first use into `~/.cache/huggingface`, outside the repo.

## Inputs

| Input | Path |
| --- | --- |
| CityFlowV2 | `../../dataset/AICity22_Track1_MTMC_Tracking/` (override with `CITYFLOW_DATASET`): GT, videos, ROI, `cam_timestamp/`, `cam_framenum/` |
| §9.3.2 BoT-SORT tracks (predicted set only) | `../tracker_comparison/cache/tracks/S05_<cam>_botsort_f1000_tracks.json` (override with `TRACKER_CACHE`); written by `track.py --scene S05 --save-tracks` |

## Run

```bash
uv run --locked python tracklets.py check                                   # FPS, frame counts, offsets, travel times
uv run --locked python tracklets.py build --set S04_gt --models siglip2_b    # prior training set (also tunes lambda)
uv run --locked python tracklets.py build --set S05_gt_f1000 --models siglip2_b
uv run --locked python tracklets.py build --set S05_gt --models siglip2_b --no-save-crops   # ~16 min on the M2, ~52 MB
uv run --locked python evaluate.py --self-test                               # vectorised priors == source functions
uv run --locked python evaluate.py                                           # small: siglip2_b x S05_gt_f1000
uv run --locked python evaluate.py --sets S05_gt                             # full, merged into the same JSON
uv run --locked python evaluate.py --add-vehicle-ci                          # vehicle-level CIs for stored results
```

`--no-save-crops` streams each crop through an in-memory JPEG (same encoder and quality) into the model and stores only `index.json` and the embeddings. On the small set this reproduced the file-based embeddings to within 4.8e-7.

`evaluate.py` merges each run into `results/S05_results.json`. It keeps the results of sets not in the run (each labelled `small` or `full`) and refuses to replace an existing set without `--overwrite`. It also stops if the recomputed S04 prior, λ tuning or time check differs from the stored values. Pass `--out cache/<name>.json` for a scratch run. `--add-vehicle-ci` recomputes per-query values from the cached embeddings with the stored λ. It writes the vehicle-level CI fields only if the stored metrics and query-level CIs reproduce exactly.

## Running on a CUDA GPU (prepared, not run yet)

- **Lock file.** `uv.lock` is universal. On Linux x86_64 it installs the PyPI wheel `torch 2.15.0` (`manylinux_2_28_x86_64`), which depends on the CUDA 13.2 runtime packages (`cuda-toolkit 13.2.2`, `nvidia-cudnn-cu13 9.26.0.51`).
  - **Supported GPUs.** According to the PyTorch 2.15 support matrix ([RFC #190385](https://github.com/pytorch/pytorch/issues/190385)), the CUDA 13.2 builds cover compute capability 7.5 and newer, so the GTX TITAN X (5.2, Maxwell) is not covered. Confirm on the machine with `torch.cuda.get_arch_list()`.
  - **Driver.** NVIDIA lists CUDA 13.2 with driver branch R595. A driver ≥ 580 meets only the CUDA 13.x *minor version compatibility* minimum, under which some features and PTX JIT do not work ([CUDA 13.5 release notes, Tables 2–3](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html); [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)). Whether this wheel runs on a 580 driver therefore has to be tested on the machine; it is not assumed.
  - **Maxwell fallback.** PyTorch 2.14 is the last release with prebuilt Maxwell wheels: `torch 2.14.1+cu126`, which pins cuDNN 9.10.2.21 (its support matrix lists CC 5.0, deprecated). Running it is a recorded version deviation; see the CUDA run plan.
- **Model revision.** `tracklets.py` pins the model revision: SigLIP2-B `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`, the snapshot used for the Mac results.
- **First comparison settings.** The first comparison uses the Mac settings: `--dtype float32` (TF32 disabled on CUDA), `--batch 32`, and the same crop and preprocessing code.
- **Separate output.** CUDA output goes to `cache/cuda/<tag>/` and never into `cache/<set>/` or `results/`.

```bash
C=cache/cuda/fp32_b32
uv run --locked python tracklets.py build --set S05_gt --models siglip2_b --no-save-crops \
  --device cuda --dtype float32 --batch 32 --cache-dir $C          # same for S04_gt and S05_gt_f1000
uv run --locked python tracklets.py verify --set S05_gt --model siglip2_b --cache-dir $C --device cuda
uv run --locked python evaluate.py --sets S05_gt --cache-dir $C --out $C/S05_results.json
# back on the Mac, after copying $C back:
uv run --locked python tracklets.py compare --set S05_gt --model siglip2_b --a cache --b $C
uv run --locked python evaluate.py --compare-results results/S05_results.json $C/S05_results.json
```

Recorded run details:

- **`<model>.json`** records the device, GPU, dtype, batch size, model revision, torch/transformers/CUDA/cuDNN versions, TF32 flags, git commit and dirty flag, and a SHA-256 of the embedding row order. `evaluate.py` refuses an embedding file whose row order does not match `index.json`.
- **`verify`** re-embeds sampled rows and checks them against the stored ones, with a shifted-row control.

λ stays at 0.01:

- **`--frozen`** (default `results/S05_results.json`) makes `evaluate.py` reuse the stored S04 prior and λ. It stops if the recomputed prior or time check differs.
- The S04 tuning recomputed on new embeddings is only recorded, under `run.lambda_recomputed_on_these_S04_embeddings`.

FP16 or larger batches are speed experiments and go to their own `--cache-dir`.

## Files

| File | Role |
| --- | --- |
| [`tracklets.py`](tracklets.py) | Dataset access and synchronized time, the `check` command, GT/predicted tracklet sets, crop extraction and embedding (file-based or streamed) |
| [`evaluate.py`](evaluate.py) | Range and KDE priors, λ tuning on S04, retrieval metrics, diagnostics, results JSON and CSV |
| `results/S05_results.json` | Everything for the scenario, small and full scopes side by side: settings, time checks, prior statistics, camera mapping and coverage, prior application and penalty rates, transfer breakdown by S04 example count and direction, per-camera-pair table, λ tuning, embedding info and results with bootstrap intervals |
| `results/time_prior_comparison.csv` | One row per model × set × condition |
| `results/report.md` | Results report |
| `cache/` (Git-ignored) | Per set: `index.json`, `crops/*.jpg`, `<model>.npy`/`.json` embeddings; build logs |

Git-ignored: `cache/`, `.venv/`, model weights (`*.pt`, `*.pth`, `*.safetensors`), `__pycache__/` and `.DS_Store`.
