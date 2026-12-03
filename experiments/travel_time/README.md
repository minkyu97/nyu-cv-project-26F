# Travel-time priors (§9.3.6)

This experiment tests whether camera-pair travel-time information improves cross-camera vehicle retrieval on CityFlowV2 (AI City Challenge 2022 Track 1). It compares three conditions on the same embeddings, queries and gallery:

| Condition | Score |
| --- | --- |
| `none` | Cosine similarity of tracklet embeddings |
| `range` | Cosine; candidates outside the camera-pair travel-time range learned from S04 GT get −10 (pushed down, not removed) |
| `kde` | Cosine + λ · log KDE density of the camera-pair travel time (KDE and λ from S04 only) |

Runs: 2026-11-19, Apple M2 (MPS, float32). Author: Yoonji Choi (yc8571).

## 1. Summary

SigLIP2-B, S05 GT tracklets, priors from S04.

| Scope | Condition | Rank-1 | Recall@5 | mAP | ΔmAP vs None | query-level CI | vehicle-level CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small: 6 cameras, frames 1–1000 (96 queries, 46 vehicles) | None | **0.521** | **0.792** | **0.631** | – | – | – |
| small | Range | 0.354 | 0.510 | 0.446 | −0.185 | [−0.296, −0.078] | [−0.335, −0.046] |
| small | KDE (λ = 0.01) | 0.417 | 0.635 | 0.503 | −0.129 | [−0.198, −0.063] | [−0.217, −0.044] |
| **full: 19 cameras, all frames (1,779 queries, 337 vehicles)** | None | 0.617 | 0.781 | 0.407 | – | – | – |
| **full** | Range | **0.696** | **0.856** | **0.476** | **+0.069** | [+0.054, +0.084] | **[+0.037, +0.103]** |
| **full** | KDE (λ = 0.01) | 0.592 | 0.792 | 0.428 | +0.021 | [+0.011, +0.031] | [+0.002, +0.041] |

- **Full S05:** Range improves every metric, and the vehicle-level intervals for ΔRank-1 and ΔmAP exclude zero. KDE raises mAP slightly. Its Rank-1 change is **borderline**: −0.025, vehicle CI [−0.054, +0.003] on the Mac vs −0.029, [−0.057, −0.001] on Linux (Section 3.1).
- **Small subset:** both priors lower mAP. KDE's Rank-1 change is also borderline: −0.104, [−0.223, +0.010] (Mac) vs −0.135, [−0.250, −0.032] (Linux).
- **Across platforms,** the Range conclusions and the sign of every ΔmAP are the same.
- **Range ranks down, it does not remove.** It changes 91.0% of candidate scores on full S05, including 38.6% of correct matches. On the small subset it changes 75.9%, including 46.3% of correct matches.
- **Settings are frozen.** All settings, including λ, were fixed on S04 before any S05 result.

## 2. Setup

### 2.1 Model, tracklets and fixed settings

| Item | Value |
| --- | --- |
| Task | Track → track vehicle retrieval. Every labelled tracklet with a correct match in another camera is a query; the gallery is every tracklet of the other cameras. Metrics: Rank-1, Recall@5, mAP. |
| Model | **SigLIP2-B/16** (`google/siglip2-base-patch16-256`, revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`), public pretrained weights, no fine-tuning. Apple M2 MPS, float32, batch 32. |
| Tracklets and crops | Up to 10 crops per tracklet, sampled uniformly over its lifetime, 5% context padding, max side 320 px. A tracklet embedding is the box-area-weighted mean of its crop embeddings. |
| Predicted tracklets (`S05_botsort_f1000` only) | BoT-SORT filter: ≥ 10 frames, inside the ROI, not static. Labels by per-frame Hungarian matching at IoU ≥ 0.3 and majority vote. |
| Prior training | **S04 GT only**: 71 vehicles, 319 tracklets. Same cameras as S05, different time period and vehicles. |
| Fixed settings | Range margin 10 s + 25% of the range; penalty −10; KDE bandwidth max(3 s, 0.2·std); **λ = 0.01**, chosen on an S04 half split (seed 0) before any S05 result. The full-scope run re-derived the S04 prior, λ tuning and time checks and stopped if any differed from the stored values; none did. No S05 result was used to change a setting. |

### 2.2 Data split and evaluation sets

- **Prior training: S04 GT.** It shares cameras with S05 but covers a different time period and different vehicles. λ is tuned on S04 only: the KDE is fitted on half of the vehicles and mAP measured on the other half. No S05 label is used to choose any setting.
- **Evaluation: S05.** Paired bootstrap intervals for the difference from `none` (Section 2.3).
- **Camera mapping.** No remapping rule is used. S04 and S05 share camera IDs c016–c029 and c033–c036, and the ordered pair (cA, cB) learned in S04 is applied to (cA, cB) in S05 by ID. S05/c010 is not in S04. Its pairs, and any pair with no S04 example, use fixed fallbacks: the global 99th-percentile gap window (148.8 s) for Range, and an exponential in the temporal gap for KDE. On full S05, 306 of the 342 ordered camera pairs evaluated have an S04 range; the other 36 all involve c010.
- **Time.** Synchronized time = `cam_timestamp` offset + (frame − 1) / FPS, with FPS = 10 (8 for S03/c015). Travel time is the difference of tracklet centre times. `tracklets.py check` verifies this against the videos.

| Evaluation set | Type | Size | Status |
| --- | --- | --- | --- |
| `S05_gt_f1000` | GT-based, **small** scope: cameras c010/c016/c020/c025/c029/c033 (the §9.3.2 subset), frames 1–1000 | 153 tracklets, 96 queries, 11,899 candidate pairs | **Evaluated** |
| `S05_gt` | GT-based, **full** scope: all 19 S05 cameras, all frames | 1,779 tracklets, 1,779 queries, 2,960,742 candidate pairs | **Evaluated**; crops streamed into the model, not stored |
| `S05_botsort_f1000` | Predicted-track-based: §9.3.2 BoT-SORT tracklets on the small-scope cameras and frames | – | Built and embedded; not evaluated |

Not run: CLIP ViT-B/16, the predicted-track (BoT-SORT) evaluation, and the fine-tuned team model, which is not available.

### 2.3 Intervals

Both intervals are 2,000 paired bootstrap resamples with seed 0 and 95% percentile intervals, around the same query-mean Δ. They differ in the resampling unit.

- **Query-level** (`dmAP_lo/hi`, `dR1_lo/hi`, `ci_unit = query`). The unit is the query: one labelled tracklet with a correct match in another camera. A vehicle seen by k cameras gives k queries, so queries are not independent and this interval is too narrow.
- **Vehicle-level** (`d*_vehicle_lo/hi`). The unit is the GT vehicle ID. Each resample draws vehicle IDs with replacement and includes all of each drawn vehicle's queries. The same vehicle draws are used for Range and KDE against None, so all three conditions are compared on identical samples.
  - It is computed from the cached embeddings with the stored λ, and is written only if the recomputed metrics and query-level CIs equal the stored values exactly (they did).
  - The implementation equals a brute-force per-vehicle resampling on synthetic data.

## 3. Differences from None

| Scope | Condition | ΔmAP | query-level CI | **vehicle-level CI** | ΔRank-1 | query-level CI | **vehicle-level CI** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | Range | −0.185 | [−0.296, −0.078] | **[−0.335, −0.046]** | −0.167 | [−0.292, −0.042] | **[−0.337, 0.000]** |
| small | KDE | −0.129 | [−0.198, −0.063] | **[−0.217, −0.044]** | −0.104 | [−0.198, −0.010] | **[−0.223, +0.010]** |
| full | Range | +0.069 | [+0.054, +0.084] | **[+0.037, +0.103]** | +0.079 | [+0.058, +0.101] | **[+0.050, +0.110]** |
| full | KDE | +0.021 | [+0.011, +0.031] | **[+0.002, +0.041]** | −0.025 | [−0.045, −0.005] | **[−0.054, +0.003]** |

The vehicle-level intervals are 1.5–2.3× wider than the query-level ones.

| Scope | Condition | ΔmAP vs None | ΔRank-1 vs None |
| --- | --- | --- | --- |
| full | Range | Better; interval excludes zero | Better; interval excludes zero |
| full | KDE | Higher, but the lower bound is only +0.002 | Borderline: upper bound +0.003 (Mac) vs −0.001 (Linux) |
| small | Range | Worse; interval excludes zero | Interval reaches 0.000 at its upper bound |
| small | KDE | Worse; interval excludes zero | Borderline: upper bound +0.010 (Mac) vs −0.032 (Linux) |

- The two scopes disagree, so the 100-s subset is not representative of the effect on full S05.
- With only 46 vehicles, the small-scope intervals are wide.

### 3.1 KDE Rank-1 on two platforms

| Scope | Mac (this run): ΔRank-1, vehicle CI | Linux: ΔRank-1, vehicle CI |
| --- | --- | --- |
| full | −0.025, [−0.054, +0.003] | −0.029, [−0.057, −0.001] |
| small | −0.104, [−0.223, +0.010] | −0.135, [−0.250, −0.032] |

The Linux values come from an independent rebuild of the embeddings (RTX 5090, CUDA float32, batch 32, same `uv.lock`, pinned model revision), evaluated with the stored λ = 0.01. The upper bounds sit next to zero, on one side on the Mac and on the other on Linux, so both KDE Rank-1 results are borderline. The Range conclusions and the sign of every ΔmAP are the same on both platforms; on full S05, Range ΔmAP is +0.069 on both.

## 4. How the conditions change scores

**Range ranks candidates down; it does not remove them.** An out-of-range candidate gets −10 added to its cosine score. On these sets cosine lies in [0.53, 0.99], so every penalised candidate falls below every in-range candidate. It stays in the list, keeps its cosine order among the other penalised candidates, and still counts toward AP. Recall@5 and Rank-1 change only through this reordering.

| Share of evaluated candidate pairs | small | full |
| --- | ---: | ---: |
| Candidates using a learned S04 pair range | 85.5% | 96.6% |
| Correct matches using a learned S04 pair range | 87.0% | 98.9% |
| Candidates using a fallback (all involve c010, which is not in S04) | 14.5% | 3.4% |
| Fallback because a shared-camera pair is missing from S04 | 0% | 0% |
| **Range: score changed, all candidates** | 75.9% | 91.0% |
| **Range: score changed, correct matches** | **46.3%** | **38.6%** |
| **Range: score changed, wrong candidates** | 76.2% | 91.2% |
| Range: penalised by the fallback window | 0% | 1.2% |
| Range: queries whose top-1 changed | 64.6% | 56.3% |
| KDE: score changed (correct / all) | 100% / 83.7% | 100% / 96.7% |
| KDE: mean adjustment, correct / wrong | −0.037 / −0.024 | −0.028 / −0.049 |
| KDE: queries whose top-1 changed | 33.3% | 57.6% |
| Candidates with a learned KDE density (pair has ≥ 2 S04 examples) | 31.2% | 40.5% |

## 5. Explaining the results: verified facts vs. inferences

### 5.1 Verified (measured; stored in `results/S05_results.json`)

1. **The time base is correct.**
   - All 44 S04/S05 videos are 10 FPS, and their frame counts equal `cam_framenum`.
   - S04 has 71 vehicles, 1,872 same-vehicle ordered pairs over 572 ordered camera pairs and a 148.8 s global window (99th-percentile gap). The S05 gaps have median 23.9 s and 99th percentile 194.5 s.
   - The vectorised priors equal the scalar reference functions in a 300 × 300 pair self-test.
2. **The range is reliable only when it rests on several S04 examples.** On full S05, the share of correct pairs inside the range is:

   | S04 examples for the pair | Correct pairs | Inside range |
   | --- | ---: | ---: |
   | 1 | 2,384 | 2.3% |
   | 2–4 | 3,736 | 62.0% |
   | 5 or more | 5,532 | 85.5% |

   324 of the 572 S04 ordered camera pairs have exactly one example, so their range is a single value ±10 s.
3. **Correct pairs travelling against the S04 direction are mostly penalised.** Inside-range share by direction, relative to the sign of the S04 range centre:

   | Direction | Correct pairs | Inside range |
   | --- | ---: | ---: |
   | Same as S04 | 7,302 | 72.6% |
   | Opposite to S04 | 4,350 | 41.4% |

4. **S04 cameras record short, staggered windows.** On the c016→c033 route: c016 0–31 s, c020 26–73 s, c025 50–106 s, c029 126–152 s, c033 151–186 s. Each S04 pair can therefore only contain travel times within a bounded interval (`observable_in_S04_s` in the per-pair table). The S05 cameras record about 340–430 s at the same time.
5. **Range separates correct from wrong candidates far better on full S05.**
   - Full: it penalises 91.2% of wrong candidates and 38.6% of correct ones.
   - Small: 76.2% of wrong and 46.3% of correct.
6. **KDE behaves differently in the two scopes.**
   - Full: it lowers wrong candidates more than correct ones on average (−0.049 vs −0.028), consistent with the mAP gain. It still changes the top-1 of 57.6% of queries. Its Rank-1 change is borderline: −0.025, vehicle-level interval [−0.054, +0.003] on the Mac vs −0.029, [−0.057, −0.001] on Linux.
   - Small: it lowers correct candidates more (−0.037 vs −0.024).
7. **The settings were not tuned on S05.** λ = 0.01 was chosen on S04 (held-out-half mAP 0.760 → 0.795) before any S05 result, and the full run confirmed the stored prior and λ were unchanged.

### 5.2 Inferred (consistent with the facts above, not directly tested)

- **Why the scopes disagree.** In the small scope, every tracklet lies within the same 100 s, so wrong candidates are rarely far apart in time and the prior has little to remove. Its errors on correct pairs (facts 2 and 3) then dominate. In full S05, many wrong candidates are minutes apart and get penalised (fact 5), which outweighs the correct pairs pushed down. The share of wrong candidates more than one window apart in each scope was not measured.
- **Why S04 is one-directional.** The staggered S04 recordings (fact 4) can only capture trips that start while the first camera records and end while the second does. This would explain both the one-direction ranges (fact 3) and the single-example pairs (fact 2). Whether traffic in S04 really is two-way during those windows was not checked.
- **Why KDE's Rank-1 does not improve while its mAP does.** KDE adjusts every score by a small amount (λ = 0.01). It improves the average position of correct matches but reshuffles near-tied top candidates. This was not analysed per query, and the Rank-1 drop itself is borderline at the vehicle level.

## 6. Limitations

- **One public model, not fine-tuned.** Only SigLIP2-B is in the results, so how the benefit of a time prior changes with a stronger Re-ID model was not tested.
- **Crops and model differ from the pipeline.** This experiment uses 10 evenly spaced crops with the public SigLIP2-B/256, while the pipeline on `main` uses the 10 largest crops with a fine-tuned SigLIP2-B/384, so the absolute mAP values here are not pipeline numbers.
- **Platform sensitivity.** The embeddings, and with them the metrics, differ slightly between the Mac run and a Linux/CUDA rebuild (Section 3.1). On the same crop files, CPU and CUDA give identical embeddings (cosine 1.0, `tracklets.py compare`), so the difference arises before the model (video decoding and JPEG encoding in the macOS vs Linux OpenCV builds) or from MPS.
- **Software versions of the stored Mac run.** The `embeddings` entries in `results/S05_results.json` for the Mac run have no `torch`, `transformers`, `platform` or `git` fields; these were added to `<model>.json` after that run. The results were committed together with this directory's `uv.lock`, which pins torch 2.15.0, transformers 5.23.0, opencv-python 4.11.0.86 and numpy 1.26.4 and has not changed since, but the versions actually loaded were not recorded.
- **Few vehicles in the small scope.** Even the vehicle-level intervals treat the 46 small-scope (337 full-scope) vehicles as independent draws; vehicles that interact at the same time and place are not modelled.
- **Unverified frame drops.** The AIC README warns that some frames are skipped or stuck. FPS and frame counts were checked, but per-frame drift was not.
- **Unverified camera identity.** S04↔S05 identity is supported by ID, resolution, ROI overlap and a coarse frame-correlation check, not by calibration.
- **Small embedding drift.** The full set was embedded with streamed crops instead of saved files. On the small set, this path reproduced the file-based tracklets exactly and the embeddings to a maximum absolute difference of 4.8e-7 (cosine ≥ 0.9999998).
- **Tracker used for predicted tracklets.** The predicted-tracklet scope (`S05_botsort_f1000`) uses the §9.3.2 BoT-SORT tracks. The pipeline on `main` (`experiments/detector_tracker_search`) uses YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40, so this scope should be re-run on that pipeline.

## 7. Next steps

Not run; each needs the owner's approval.

1. CLIP ViT-B/16 on the cached sets (`--models clip_b16`). The full S05 set would need its CLIP embeddings built first.
2. Predicted-track evaluation on `S05_botsort_f1000`, which is already embedded. A matching full-S05 predicted set would need detection on all 19 cameras, about 2 h on the M2.
3. A symmetric prior, or a range that requires a minimum number of S04 examples. This changes the method and needs team agreement.

## 8. Code and reproduction

| File | Role |
| --- | --- |
| [`tracklets.py`](tracklets.py) | Dataset access and synchronized time, the `check` command, GT/predicted tracklet sets, crop extraction and embedding (file-based or streamed) |
| [`evaluate.py`](evaluate.py) | Range and KDE priors, λ tuning on S04, retrieval metrics, diagnostics, results JSON and CSV |
| [`results/S05_results.json`](results/S05_results.json) | Everything for the scenario, small and full scopes side by side: settings, time checks, prior statistics, camera mapping and coverage, prior application and penalty rates, transfer breakdown by S04 example count and direction, per-camera-pair table, λ tuning, embedding info and results with bootstrap intervals |
| [`results/time_prior_comparison.csv`](results/time_prior_comparison.csv) | One row per model × set × condition |
| `cache/` (Git-ignored) | Per set: `index.json`, `crops/*.jpg`, `<model>.npy`/`.json` embeddings; build logs |

Git-ignored: `cache/`, `.venv/`, model weights (`*.pt`, `*.pth`, `*.safetensors`), `__pycache__/` and `.DS_Store`.

### 8.1 Environment and inputs

```bash
cd experiments/travel_time
uv sync --locked
```

The environment is Python 3.12, torch, transformers, OpenCV, NumPy 1.26 and SciPy. With `--device auto` (the default), the code uses CUDA if available, then MPS (Apple Silicon), then CPU. Model weights download from Hugging Face on first use into `~/.cache/huggingface`, outside the repo.

| Input | Path |
| --- | --- |
| CityFlowV2 | `../../dataset/AICity22_Track1_MTMC_Tracking/` (override with `CITYFLOW_DATASET`): GT, videos, ROI, `cam_timestamp/`, `cam_framenum/` |
| §9.3.2 BoT-SORT tracks (predicted set only) | `../tracker_comparison/cache/tracks/S05_<cam>_botsort_f1000_tracks.json` (override with `TRACKER_CACHE`); written by `track.py --scene S05 --save-tracks`. These tracks come from `experiments/tracker_comparison` (PR #6), which will be on `main` once #6 is merged. |

### 8.2 Run

```bash
uv run --locked python tracklets.py check                                   # FPS, frame counts, offsets, travel times
uv run --locked python tracklets.py build --set S04_gt --models siglip2_b    # prior training set (also tunes lambda)
uv run --locked python tracklets.py build --set S05_gt_f1000 --models siglip2_b
uv run --locked python tracklets.py build --set S05_gt --models siglip2_b --no-save-crops   # ~16 min on the M2, ~52 MB
uv run --locked python evaluate.py --self-test                               # vectorised priors == scalar reference functions
uv run --locked python evaluate.py                                           # small: siglip2_b x S05_gt_f1000
uv run --locked python evaluate.py --sets S05_gt                             # full, merged into the same JSON
uv run --locked python evaluate.py --add-vehicle-ci                          # vehicle-level CIs for stored results
```

`--no-save-crops` streams each crop through an in-memory JPEG (same encoder and quality) into the model and stores only `index.json` and the embeddings. On the small set this reproduced the file-based embeddings to within 4.8e-7.

`evaluate.py` merges each run into `results/S05_results.json`. It keeps the results of sets not in the run (each labelled `small` or `full`) and refuses to replace an existing set without `--overwrite`. It also stops if the recomputed S04 prior, λ tuning or time check differs from the stored values. Pass `--out cache/<name>.json` for a scratch run. `--add-vehicle-ci` recomputes per-query values from the cached embeddings with the stored λ. It writes the vehicle-level CI fields only if the stored metrics and query-level CIs reproduce exactly.

### 8.3 Running on a CUDA GPU

An independent rebuild on an RTX 5090 (CUDA float32, same `uv.lock`, pinned model revision) ran this path and reproduced the full-scope result (Range ΔmAP +0.069). It was not tested on a Maxwell GPU.

- **Lock file.** `uv.lock` is universal. On Linux x86_64 it installs the PyPI wheel `torch 2.15.0` (`manylinux_2_28_x86_64`), which depends on the CUDA 13.2 runtime packages (`cuda-toolkit 13.2.2`, `nvidia-cudnn-cu13 9.26.0.51`).
  - **Supported GPUs.** According to the PyTorch 2.15 support matrix ([RFC #190385](https://github.com/pytorch/pytorch/issues/190385)), the CUDA 13.2 builds cover compute capability 7.5 and newer, so the GTX TITAN X (5.2, Maxwell) is not covered. Confirm on the machine with `torch.cuda.get_arch_list()`.
  - **Driver.** NVIDIA lists CUDA 13.2 with driver branch R595. A driver ≥ 580 meets only the CUDA 13.x *minor version compatibility* minimum, under which some features and PTX JIT do not work ([CUDA 13.5 release notes, Tables 2–3](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html); [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)). Whether this wheel runs on a 580 driver therefore has to be tested on the machine; it is not assumed.
  - **Maxwell fallback.** PyTorch 2.14 is the last release with prebuilt Maxwell wheels: `torch 2.14.1+cu126`, which pins cuDNN 9.10.2.21 (its support matrix lists CC 5.0, deprecated). Running it is a version deviation and must be recorded.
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

- **`<model>.json`** records the device, GPU, dtype, batch size, model revision, torch/transformers/CUDA/cuDNN versions, TF32 flags, git commit and dirty flag, and a SHA-256 of the embedding row order, for embeddings built with the current code (the stored Mac run predates these fields; see Section 6). `evaluate.py` refuses an embedding file whose row order does not match `index.json`.
- **`verify`** re-embeds sampled rows and checks them against the stored ones, with a shifted-row control.

λ stays at 0.01:

- **`--frozen`** (default `results/S05_results.json`) makes `evaluate.py` reuse the stored S04 prior and λ. It stops if the recomputed prior or time check differs.
- The S04 tuning recomputed on new embeddings is only recorded, under `run.lambda_recomputed_on_these_S04_embeddings`.

FP16 or larger batches are speed experiments and go to their own `--cache-dir`.
