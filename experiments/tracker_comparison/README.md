# Tracker comparison (§9.3.2)

This experiment compares five single-camera trackers on the same YOLO26x detection caches for CityFlowV2 (AI City Challenge 2022 Track 1): ByteTrack, BoT-SORT, OC-SORT, FastTrack and TrackTrack. The detector, tracker parameters and evaluation stay fixed, so only the tracker changes. It reproduces the tracker grid of `alt2_track_offline.py` and `arch_lib.py` at commit `f38b08f1c3fde08a8684129b99eee6343d97b733` (branch `poc/sam-and-yolo-pipeline`) and runs in its own locked environment.

For the full analysis (per-camera breakdown, c029 failure case, runtime, recommendation and limitations), see [`results/report.md`](results/report.md).

## Results

Setup: YOLO26x detections (Apple M2 MPS, float32, batch 1), Ultralytics default tracker settings, GT-masked evaluation at IoU 0.3. S02 uses c006–c009, frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033, frames 1–1,000.

| Tracker | S02 IDF1 | S02 ID-sw | S05 IDF1 | S05 ID-sw | S05 IDs/GT | S05 ms/frame (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 95.99% | 18 | 92.21% | 56 | 1.230 | 1.98 |
| BoT-SORT | 98.31% | 15 | 94.43% | 35 | 1.165 | 2.10 |
| OC-SORT | 96.09% | 16 | 92.27% | 52 | 1.175 | 3.06 |
| FastTrack | 97.12% | 14 | **95.49%** | 22 | 1.122 | 2.58 |
| TrackTrack | **98.42%** | **1** | 93.73% | **21** | **1.115** | 2.38 |

Against the source CUDA FP16 run, |ΔIDF1| is at most 0.003 on S02 and at most 0.013 on S05 (OC-SORT −0.0125, FastTrack +0.0090). The S05 differences go in both directions, so they are not attributed to a single cause.

| File | Contents |
| --- | --- |
| [`results/S02_results.json`](results/S02_results.json), [`results/S05_results.json`](results/S05_results.json) | Everything for one scene. `config` holds the settings, `detection_caches` the cache size and `detect.py` stats per camera, `runs` one record per camera × tracker with all metrics, and `summary` one aggregate per tracker with the source-run reference and delta. |
| [`results/tracker_comparison.csv`](results/tracker_comparison.csv) | Final table with one row per scene × tracker, built from the `summary` blocks. |
| [`results/report.md`](results/report.md) | Results report. |
| `results/figures/S05_c029_fasttrack_vs_tracktrack_f<frame>.jpg` | GT 510 ID-switch example used in the report. |

### Aggregation

The `summary` blocks and the CSV follow the source rule in `alt2_track_offline.py`:

```python
agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
```

- `num_switches` is summed over the cameras of a scene. `gt_tracks`, a count, is also summed.
- `idf1`, `idp`, `idr`, `recall`, `pred_ids_per_gt_track`, `dominant_id_coverage` and `ms_per_frame_this_machine` are unweighted means over cameras, so each camera has equal weight. They are not pooled over frames or GT tracks.
- Means are rounded to 6 decimals. `delta_idf1` is computed from the unrounded mean.
- `source_idf1` and `source_num_switches` are the CUDA FP16 values from `alt2_det_tracker_grid.json` at f38b08f, stored in `SOURCE_REFERENCE` in `track.py`. They are only filled in when a tracker has results for the scene's full camera subset.

## Selection rule (full run)

This rule was fixed before any scene-level result of the full run (`run_full.sh`, all cameras of S01–S05, full length, `results/full/`) was summarized. `summarize_full.py` applies it.

- **Primary metric: macro mean IDF1.** This is the unweighted mean of the 5 scenario means (S01–S05). Each scenario mean is the unweighted mean of IDF1 over its cameras, the same rule as `summarize_runs`. The tracker with the highest macro mean IDF1 is selected unless the tie rule applies.
- **Secondary metric: pooled IDF1 over all cameras.** It is computed as `2·ΣIDTP / (2·ΣIDTP + ΣIDFP + ΣIDFN)`. The counts are recovered per camera from the stored `idr` and `idp` and the number of GT boxes `n_gt` in frames 1..`n_frames` of `gt.txt`:
  - `IDTP = round(idr·n_gt)`
  - `IDFN = n_gt − IDTP`
  - `IDFP = round(IDTP/idp − IDTP)`

  It is reported, but it does not decide the selection.
- **Tie rule.** A paired bootstrap resamples cameras with replacement within each scenario, using the same draw for every tracker (2000 resamples, fixed seed). If the 95% percentile CI of the macro-mean IDF1 difference between the top two trackers includes 0, they are tied. Ties are broken in this order:
  1. Lower mean IDs/GT (`pred_ids_per_gt_track`).
  2. Fewer total ID switches, summed over all cameras.
  3. Faster ms/frame.

  The two means use the same macro rule as IDF1: the unweighted mean of scenario means. ms/frame on the shared server is noisy, so it is only the last resort.

## Full run results (S01–S05)

**Conclusion.**

- **Default detections (run A): TrackTrack.** The pre-registered selection rule above was applied to run A only. A uses YOLO26x float32 detections, batch 1, with no extra NMS. TrackTrack ranks first on macro IDF1 and is selected on the tie-break (mean IDs/GT), not on a significant IDF1 lead over FastTrack.
- **This result depends on running without NMS.** Under #11's pipeline conditions (run C: fp16, batch 8, class-agnostic NMS at IoU 0.40 before tracking), **BoT-SORT ranks first on both macro and pooled IDF1**. TrackTrack − BoT-SORT is −0.0143 macro IDF1, 95% CI [−0.0203, −0.0087]. This agrees with the choice of #11 (main, `fd36099`, `experiments/detector_tracker_search`), whose photo-search mAP rule chose YOLO26x + BoT-SORT with NMS 0.40.
- **Runs B and C are descriptive.** No selection was made on them. `summarize_full.py` writes a `selection.json` (including a `selected` field) for every results directory automatically. The files in `results/full_nms040/` and `results/full_fp16b8_nms040/` are therefore not a new decision. See [NMS 0.40 variants](#nms-040-variants-b-and-c-descriptive).

Setup of run A:

| Item | Value |
| --- | --- |
| Run | `run_full.sh` at commit `768efad`, on 2026-12-02 |
| Coverage | All 59 cameras of S01–S05, full video length (210–4,299 frames per camera) |
| Detections | YOLO26x, CUDA float32, batch 1, RTX 2080 Ti |
| Tracking | CPU, Ultralytics default parameters, GT-masked evaluation at IoU 0.3 |
| Summary | `summarize_full.py`, which writes [`results/full/summary.csv`](results/full/summary.csv), [`results/full/selection.json`](results/full/selection.json) and [`results/full/figures/macro_idf1_ci.png`](results/full/figures/macro_idf1_ci.png). Per-camera results are in `results/full/<S>/<cam>_results.json`. |

### Per scenario

Mean IDF1 and mean IDs/GT are unweighted means over the scenario's cameras. Switches are summed. Pooled IDF1 is computed from the summed recovered IDTP/IDFP/IDFN.

| Scene | Cams | Tracker | Mean IDF1 | Pooled IDF1 | ID-sw | Mean IDs/GT |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| S01 | 5 | ByteTrack | 0.9233 | 0.9218 | 101 | 1.204 |
| | | BoT-SORT | 0.9344 | 0.9313 | 69 | 1.134 |
| | | OC-SORT | 0.9221 | 0.9207 | 83 | 1.160 |
| | | FastTrack | 0.9577 | 0.9587 | 48 | 1.117 |
| | | TrackTrack | **0.9608** | 0.9587 | 18 | 1.044 |
| S02 | 4 | ByteTrack | 0.9210 | 0.9236 | 63 | 1.121 |
| | | BoT-SORT | 0.9424 | 0.9425 | 39 | 1.076 |
| | | OC-SORT | 0.9233 | 0.9248 | 55 | 1.093 |
| | | FastTrack | 0.9451 | 0.9446 | 33 | 1.068 |
| | | TrackTrack | **0.9494** | 0.9497 | 11 | 1.029 |
| S03 | 6 | ByteTrack | 0.9633 | 0.9586 | 13 | 1.125 |
| | | BoT-SORT | 0.9731 | 0.9606 | 6 | 1.065 |
| | | OC-SORT | 0.9358 | 0.9592 | 9 | 1.077 |
| | | FastTrack | 0.9709 | 0.9748 | 10 | 1.113 |
| | | TrackTrack | **0.9821** | 0.9761 | 7 | 1.073 |
| S04 | 25 | ByteTrack | 0.9112 | 0.9181 | 106 | 1.240 |
| | | BoT-SORT | 0.9363 | 0.9405 | 79 | 1.171 |
| | | OC-SORT | 0.9131 | 0.9199 | 113 | 1.209 |
| | | FastTrack | **0.9426** | 0.9387 | 80 | 1.210 |
| | | TrackTrack | 0.9396 | 0.9223 | 51 | 1.135 |
| S05 | 19 | ByteTrack | 0.9267 | 0.9158 | 528 | 1.217 |
| | | BoT-SORT | 0.9434 | 0.9311 | 308 | 1.128 |
| | | OC-SORT | 0.9299 | 0.9158 | 512 | 1.190 |
| | | FastTrack | 0.9463 | 0.9355 | 309 | 1.140 |
| | | TrackTrack | **0.9466** | 0.9347 | 182 | 1.101 |

### Rankings

| Tracker | Macro IDF1 (primary) | 95% CI | Pooled IDF1 (secondary) | Total ID-sw | Macro IDs/GT |
| --- | ---: | --- | ---: | ---: | ---: |
| TrackTrack | **0.9557** (1) | [0.9441, 0.9669] | 0.9398 (2) | 269 | 1.076 |
| FastTrack | 0.9525 (2) | [0.9420, 0.9634] | **0.9412** (1) | 480 | 1.129 |
| BoT-SORT | 0.9459 (3) | [0.9353, 0.9562] | 0.9341 (3) | 501 | 1.115 |
| ByteTrack | 0.9291 (4) | [0.9152, 0.9417] | 0.9191 (5) | 811 | 1.182 |
| OC-SORT | 0.9249 (5) | [0.9077, 0.9391] | 0.9192 (4) | 772 | 1.146 |

**Macro and pooled IDF1 disagree on first place.**

- Macro IDF1 weights each scenario equally, and each camera equally within its scenario. Pooled IDF1 weights each camera by its number of GT boxes (`n_gt`). S05 holds 64.9% of all GT boxes.
- The pooled gap is small: TrackTrack − FastTrack = −0.0014.
- **It is driven by three S05 cameras with many GT boxes where FastTrack leads.** Together these hold 15.5% of all GT boxes:

  | Camera | n_gt | Rank by n_gt (of 59) | ΔIDF1 (TrackTrack − FastTrack) |
  | --- | ---: | ---: | ---: |
  | S05/c026 | 13,118 | 4th | −0.093 |
  | S05/c027 | 11,142 | 9th | −0.049 |
  | S05/c034 | 14,963 | 2nd | −0.030 |

- Removing S05/c026 alone reverses the pooled order (+0.0034). Removing all three gives +0.0083.
- This is not a general pattern of TrackTrack doing worse on large cameras. Other large cameras favour TrackTrack: S05/c022 (6th by n_gt, +0.087) and S05/c029 (5th by n_gt, +0.023). The Spearman ρ between n_gt and ΔIDF1 over all 59 cameras is only −0.17.
- Pooled IDF1 is the secondary metric and does not change the selection, but the disagreement is part of the result.
- The leave-one-camera-out contributions are in [`results/full/analysis/pooled_gap_contributions.csv`](results/full/analysis/pooled_gap_contributions.csv), written by `camera_features.py`.

### Bootstrap CI and tie rule

Paired bootstrap of the macro IDF1 difference: 2000 resamples, seed 20261202, cameras resampled within each scenario.

| TrackTrack minus | Difference | 95% CI | Includes 0 |
| --- | ---: | --- | --- |
| FastTrack | +0.0032 | [−0.0042, +0.0109] | yes |
| BoT-SORT | +0.0098 | [+0.0017, +0.0199] | no |
| ByteTrack | +0.0266 | [+0.0162, +0.0393] | no |
| OC-SORT | +0.0308 | [+0.0166, +0.0483] | no |

- The CI of the top two (TrackTrack, FastTrack) includes 0, so they are **tied**.
- The first tie-break, lower macro IDs/GT (1.076 vs 1.129), selects **TrackTrack**. The second key, total ID switches (269 vs 480), would have chosen the same tracker. ms/frame was not needed.
- TrackTrack is significantly better than BoT-SORT, ByteTrack and OC-SORT on macro IDF1.

### Sample run vs full run

The committed sample results (`results/S02_results.json`, `results/S05_results.json`) differ from the full run in two ways:

- They use Mac MPS detection caches. On S05/c029 (1000 frames), switching to CUDA detections changed IDF1 by at most 0.005.
- They cover fewer frames, and on S05 fewer cameras.

| Scene | Sample (committed) ranking | Full-run ranking |
| --- | --- | --- |
| S02 | TrackTrack > BoT-SORT > FastTrack > OC-SORT > ByteTrack (4 cams × 600 frames) | TrackTrack > **FastTrack > BoT-SORT** > OC-SORT > ByteTrack (4 cams, full length) |
| S05 | FastTrack > BoT-SORT > TrackTrack > OC-SORT > ByteTrack (6 cams × 1000 frames) | **TrackTrack > FastTrack > BoT-SORT** > OC-SORT > ByteTrack (19 cams, full length) |
| S05, sample cameras only | (as above) | FastTrack > BoT-SORT > TrackTrack > OC-SORT > ByteTrack (same 6 cams, full length; unchanged) |

- **S02:** full-length videos lower IDF1 by 0.026–0.041 for every tracker, and only #2 and #3 swap.
- **S05:** the ranking changes because of the 13 cameras outside the sample, not because of the longer videos. On the 6 sample cameras the order is unchanged, with FastTrack ahead of BoT-SORT by 0.0001.
- **Overall:** the sample results pointed to FastTrack, and the full run under the rule selects TrackTrack. The two are statistically tied on macro IDF1.

### Per-camera analysis

`camera_features.py` computes the features below for every camera and compares them with the per-camera IDF1 differences. The analysis is descriptive only: there are 59 cameras, they are not independent samples, and no p-values are reported. Outputs:

- [`results/full/analysis/camera_features.csv`](results/full/analysis/camera_features.csv)
- [`results/full/analysis/correlations.csv`](results/full/analysis/correlations.csv)
- [`results/full/analysis/winners.csv`](results/full/analysis/winners.csv)
- [`results/full/figures/dets_per_frame_vs_dIDF1_tracktrack_fasttrack.png`](results/full/figures/dets_per_frame_vs_dIDF1_tracktrack_fasttrack.png)

**Cameras won (highest IDF1):**

| Tracker | Cameras won |
| --- | ---: |
| TrackTrack | 21 |
| FastTrack | 19 |
| BoT-SORT | 11 |
| OC-SORT | 2 |
| ByteTrack | 1 |

Five cameras are exact ties and are not counted above: BoT-SORT+TrackTrack 2, ByteTrack+BoT-SORT 1, FastTrack+TrackTrack 1, and all five trackers 1 (S04/c021).

**Spearman ρ between each camera feature and ΔIDF1** (n = 59):

| Feature | TrackTrack − FastTrack | TrackTrack − BoT-SORT |
| --- | ---: | ---: |
| Detections per frame (conf ≥ 0.1) | +0.143 | −0.246 |
| Median box area / frame area | −0.028 | −0.059 |
| Overlap rate (share of detections with IoU ≥ 0.3 to another in the same frame) | +0.057 | −0.004 |
| Video length (frames) | +0.006 | +0.047 |
| GT tracks | −0.057 | +0.045 |

**No camera feature shows a clear relationship with either difference (all |ρ| ≤ 0.25).** Picking a different tracker per camera from these features would therefore have no basis. This supports using a single tracker.

**c029.**

- In the 1000-frame sample, TrackTrack was the weakest tracker on S05/c029 (IDF1 0.790; see `results/report.md`).
- Over the full video (3,545 frames), TrackTrack leads FastTrack on S05/c029 by 0.0225 (0.8431 vs 0.8206). BoT-SORT wins the camera with 0.8475.
- The camera ID c029 also exists in S04, a different 260-frame video. TrackTrack wins there with 0.9036.

### NMS 0.40 variants (B and C, descriptive)

These runs repeat A with #11's detection settings. The detector weights (same SHA-256), confidence threshold (0.1), classes, image size, trackers and evaluation are unchanged.

| Run | Detections | Extra NMS before tracking | Detection rows (59 cams) | Results |
| --- | --- | --- | ---: | --- |
| A | CUDA float32, batch 1 (`detect.py`) | none | 1,877,684 | `results/full/` |
| B | the same caches as A | class-agnostic, IoU 0.40 (`nms_filter.py`) | 1,667,675 | `results/full_nms040/` |
| C | CUDA fp16 (`quantize=16`), batch 8 (`detect_fp16b8.py`) | class-agnostic, IoU 0.40 (`nms_filter.py`) | 1,669,166 (1,880,453 before NMS) | `results/full_fp16b8_nms040/` |

- `nms_filter.py` reproduces `vehicle_search/track.py::nms` and `::apply_nms` at `fd36099`. It was checked against #11's own function on 8 caches (406,644 rows) and a hand-made edge case, and kept identical rows.
- `detect_fp16b8.py` reproduces `vehicle_search/detect.py::_yolo` and `::detect_camera` at `fd36099`.
- `run_full.sh --dets-dir <caches> --out-dir results/<name> --no-detect` ran the trackers on CPU. The exit check (no committed file under `results/` changed) passed for both runs.
- B and C were run on 2026-12-02/03. `compare_variants.py` builds the table below with the aggregation and bootstrap functions of `summarize_full.py`.

Macro IDF1, mean recall and mean IDs/GT are macro means (the unweighted mean of scenario means). Switches are summed over all 59 cameras.

| Tracker | Macro IDF1 A / B / C | Pooled IDF1 A / B / C | Mean recall A / B / C | Total ID-sw A / B / C | Mean IDs/GT A / B / C |
| --- | --- | --- | --- | --- | --- |
| ByteTrack | 0.9291 / 0.9608 / 0.9607 | 0.9191 / 0.9499 / 0.9497 | 0.9795 / 0.9821 / 0.9822 | 811 / 362 / 363 | 1.182 / 1.091 / 1.093 |
| BoT-SORT | 0.9459 / **0.9704** / **0.9705** | 0.9341 / **0.9575** / **0.9574** | 0.9923 / 0.9950 / 0.9950 | 501 / 268 / 275 | 1.115 / 1.065 / 1.065 |
| OC-SORT | 0.9249 / 0.9539 / 0.9542 | 0.9192 / 0.9496 / 0.9495 | 0.9697 / 0.9720 / 0.9724 | 772 / 283 / 276 | 1.146 / 1.061 / 1.063 |
| FastTrack | 0.9525 / 0.9600 / 0.9602 | **0.9412** / 0.9493 / 0.9496 | 0.9825 / 0.9821 / 0.9823 | 480 / 386 / 387 | 1.129 / 1.103 / 1.103 |
| TrackTrack | **0.9557** / 0.9566 / 0.9562 | 0.9398 / 0.9404 / 0.9402 | 0.9711 / 0.9709 / 0.9709 | 269 / 290 / 293 | 1.076 / 1.077 / 1.078 |

| Run | Macro IDF1 ranking | Pooled IDF1 ranking | TrackTrack − BoT-SORT (macro) | 95% CI |
| --- | --- | --- | ---: | --- |
| A | TrackTrack > FastTrack > BoT-SORT > ByteTrack > OC-SORT | FastTrack > TrackTrack > BoT-SORT > OC-SORT > ByteTrack | +0.0098 | [+0.0017, +0.0199] |
| B | BoT-SORT > ByteTrack > FastTrack > TrackTrack > OC-SORT | BoT-SORT > ByteTrack > OC-SORT > FastTrack > TrackTrack | −0.0138 | [−0.0194, −0.0084] |
| C | BoT-SORT > ByteTrack > FastTrack > TrackTrack > OC-SORT | BoT-SORT > ByteTrack > FastTrack > OC-SORT > TrackTrack | −0.0143 | [−0.0203, −0.0087] |

The CIs use the paired bootstrap of the selection rule (2000 resamples, seed 20261202, cameras resampled within each scenario).

- **The NMS drives the change, not the precision.**
  - B (float32 + NMS) and C (fp16 batch 8 + NMS) differ by at most 0.0004 in macro IDF1 for every tracker.
  - fp16 batch 8 changes the detection count by only +0.15% before NMS.
  - The NMS removes 11.2% of the rows.
- **The NMS helps four trackers and leaves TrackTrack almost unchanged.**
  - ByteTrack, BoT-SORT, OC-SORT and FastTrack gain 0.0075–0.032 macro IDF1, and their total ID switches fall by 20–64%.
  - TrackTrack changes by less than 0.001, and its switches rise slightly (269 → 290/293).
  - A possible reason, **not verified**, is that TrackTrack already suppresses overlapping detections itself, so the extra NMS removes little that it would have used.

**Remaining differences from #11, even in run C:**

1. **No tracklet filter.** Before indexing, #11 keeps only tracks with at least 10 frames, at least 50% of bottom-centre points inside the ROI, and centre movement of at least 0.75 × the median box height. IDF1 here is computed on the raw tracks.
2. **Library versions.** This run uses torch 2.15.0+cu132 and numpy 1.26.4; main uses torch 2.10.0+cu128 and numpy 2.5.4. ultralytics 8.4.199 and lap 0.5.13 are the same.
3. **Metric.** This run measures single-camera IDF1 on all 59 cameras of S01–S05. #11 measures photo-search mAP of the index on S02 only.

### Caveats

- **S05 is no longer held out.** S05 (and S02) are CityFlowV2 validation scenarios, and both were used for this selection. Tracking results on S05 can no longer serve as a held-out estimate for the selected tracker.
- **Default tracker parameters.** Only Ultralytics defaults and only YOLO26x detections were used.
- **ms/frame is noisy.** It was measured on a shared server where other users' jobs were running, so it is not a benchmark.

## Setup

```bash
cd experiments/tracker_comparison
uv sync --locked
uv run --locked python track.py --check-trackers   # five lines ending in OK
```

The environment is Python 3.12 with pinned `numpy==1.26.4`, `ultralytics==8.4.199`, `lap==0.5.13` and `motmetrics==1.4.0`. Trackers run on CPU. If `lap` fails to build on macOS ARM64, do not substitute `lapx`, because ByteTrack and BoT-SORT use its assignment solver. Build `lap` from source (`brew install gcc`) or run on the HPC instead.

## Input data

| Input | Path | Notes |
| --- | --- | --- |
| Dataset | `../../dataset/AICity22_Track1_MTMC_Tracking/` | Set `CITYFLOW_DATASET` to use another location. |
| Video, GT | `<dataset>/validation/<SCENE>/<cam>/vdo.avi`, `.../gt/gt.txt` | GT columns 1–6 are `[frame, id, x, y, w, h]`. |
| Detection caches | `cache/dets/yolo26x/<SCENE>_<cam>.npy` + `.json` | Written by `detect.py`. Format: `float32 (N, 7)` `[frame, x, y, w, h, score, coco_cls]`, 1-based frames, score ≥ 0.1, car/bus/truck. The JSON records the requested and actual device, precision, batch size, GPU (if any), FPS, library versions, git commit and the weights' SHA-256. Git-ignored. |

## Run

```bash
# 1. Detection caches (MPS or CPU; the source used CUDA FP16 batch 8).
for c in c006 c007 c008 c009; do uv run --locked python detect.py --scen S02 --cam $c --max-frames 600; done
for c in c010 c016 c020 c025 c029 c033; do uv run --locked python detect.py --scen S05 --cam $c --max-frames 1000; done

# 2. Tracker grid -> results/<SCENE>_results.json and results/tracker_comparison.csv
uv run --locked python track.py --scene S02
uv run --locked python track.py --scene S05 --save-tracks     # tracks -> cache/tracks/

# Subset: new runs merge into the scene file; existing runs need --overwrite.
uv run --locked python track.py --scene S05 --cams c029 --trackers fasttrack --overwrite
# Debug run kept out of results/:
uv run --locked python track.py --scene S02 --cams c009 --trackers bytetrack --out cache/debug/S02_results.json

# 3. Rebuild only the CSV from the scene files (no tracker is run).
uv run --locked python track.py --summarize

# 4. Figures (need --save-tracks output).
uv run --locked python visualize.py id-switch            # -> results/figures/
uv run --locked python visualize.py frames --scene S05 --cam c029 \
  --tracks cache/tracks/S05_c029_fasttrack_f1000_tracks.json --frames 275 429   # -> cache/figures/
```

`track.py` stops if a cache covers fewer frames than requested. Note that `detect.py` defaults to a 300-frame smoke run.

## Running on a CUDA GPU (prepared; not yet run on a server)

There are two separate CUDA-server runs:

| Run | Detection cache | Tracking + evaluation | Output (Git-ignored) |
| --- | --- | --- | --- |
| **A** | existing Mac caches (MPS, float32, batch 1), copied to `cache/dets/yolo26x/` | CPU (`CUDA_VISIBLE_DEVICES=""`) | `cache/runs/A_mac_dets_cpu/S0x_results.json` |
| **B** | new caches from `detect.py --device cuda`: float32, batch 1, imgsz 640, conf 0.1, the same as the Mac | CPU | caches `cache/dets_cuda_fp32/yolo26x/`, results `cache/runs/B_cuda_fp32_dets/S0x_results.json` |

Run A must reproduce every metric of `results/S0x_results.json` apart from timing fields.

FP16 and larger batches are not part of either run.

```bash
# Run B: detection on the GPU into a separate cache directory, then CPU tracking
uv run --locked python detect.py --scen S02 --cam c009 --max-frames 600 --device cuda --out-dir cache/dets_cuda_fp32/yolo26x
uv run --locked python track.py --scene S02 --dets-dir cache/dets_cuda_fp32/yolo26x --out cache/runs/B_cuda_fp32_dets/S02_results.json
```

Safeguards and records:

- **`detect.py` device check.**
  - `--device` takes `auto|cuda|mps|cpu`; auto tries CUDA, then MPS, then CPU.
  - A requested device that is not available stops the script.
  - After the run, the script checks that Ultralytics actually ran on that device in float32. Otherwise it writes no cache.
  - It never overwrites an existing cache without `--overwrite`.
  - On CUDA it disables TF32 (only relevant on Ampere and newer).
  - The stats JSON records the actual device, GPU name, compute capability, PyTorch arch list, driver, CUDA/cuDNN versions, library versions, git commit and dirty flag, and the SHA-256 of `yolo26x.pt`.
- **`track.py` records.**
  - Each run's `dets` field is the cache file actually read.
  - Each invocation appends host, git state, package versions and `CUDA_VISIBLE_DEVICES` to `invocations` in the results JSON.
  - Results are only written to `results/` and the CSV when `--out` points there.

GPU support:

- **Locked environment.** `uv.lock` installs PyPI `torch 2.15.0`, which depends on the CUDA 13.2 runtime. Per the PyTorch 2.15 support matrix ([RFC #190385](https://github.com/pytorch/pytorch/issues/190385)), those builds cover compute capability 7.5 and newer.
- **GTX TITAN X (5.2, Maxwell).** It is therefore not covered. On it, Run B needs `torch 2.14.1+cu126` / `torchvision 0.29.1+cu126`, the last PyTorch with Maxwell wheels; all other packages stay at their `uv.lock` versions.
- **Recording.** This is a version deviation and is recorded in the stats and `invocations`.

Both statements must be confirmed on the machine with `torch.cuda.get_arch_list()`.

## Code

| File | Role |
| --- | --- |
| [`detect.py`](detect.py) | Writes one camera's YOLO26x detection cache and stats. It reproduces `alt1_detect_cache.py` (imgsz 640, conf ≥ 0.1, COCO classes 2/5/7) on MPS/CPU. |
| [`track.py`](track.py) | Main experiment: the tracker adapter (`Dets`, `make_tracker`, `track_step`, verbatim from `arch_lib.py`), the evaluation (`iou_matrix`, `eval_tracks_vs_gt`, verbatim from `common.py`), the scene-grid runner, the scene results JSON and the comparison CSV. |
| [`visualize.py`](visualize.py) | Supporting figures: `frames` (detections, GT and tracks on selected frames) and `id-switch` (the S05/c029 GT 510 FastTrack vs TrackTrack panels). |

Evaluation protocol (identical to `alt2_track_offline.py` and `common.py::eval_tracks_vs_gt`):

- Trackers are reset per camera and stepped on every frame 1..N, including frames without detections.
- `img=None` in `tracker.update()` disables global motion compensation, which suits static CCTV cameras.
- Matching uses IoU threshold 0.3, because CityFlowV2 GT boxes cover about twice the area of a tight box.
- GT masking: predictions that overlap no GT box at IoU ≥ 0.3 are dropped, because GT only annotates vehicles seen by at least two cameras.
- IDF1, IDP, IDR, recall and ID switches come from `motmetrics 1.4.0`.
  - `pred_ids_per_gt_track` is the mean number of predicted IDs matched to each GT track.
  - `dominant_id_coverage` is the mean share of a GT track's frames covered by its most frequent predicted ID.
- `ms_per_frame_this_machine` times only the tracker loop, on the Apple M2 CPU. The source HPC CPU speeds (`alt2b_tracker_speed.json`, S05) were:

  | Tracker | ms/frame |
  | --- | ---: |
  | ByteTrack | 0.95 |
  | BoT-SORT | 0.91 |
  | OC-SORT | 1.69 |
  | FastTrack | 1.18 |
  | TrackTrack | 1.07 |

## Layout

```text
tracker_comparison/
├── detect.py  track.py  visualize.py
├── pyproject.toml  uv.lock  .python-version  .gitignore  README.md
├── results/                          shared results (tracked)
│   ├── S02_results.json  S05_results.json
│   ├── tracker_comparison.csv
│   ├── report.md
│   └── figures/S05_c029_fasttrack_vs_tracktrack_f{0275,0285,0429,0443}.jpg
└── cache/                            local only (Git-ignored)
    ├── dets/yolo26x/                 <SCENE>_<cam>.npy + .json detection caches
    ├── tracks/                       <SCENE>_<cam>_<tracker>_f<N>_tracks.json
    ├── preliminary/                  S02/c009 300-frame cache, ByteTrack run, debug frames
    └── backup/                       original per-run JSONs, old summaries, pre-refactor code, Archive.zip
```

Naming: `<SCENE>` is the CityFlowV2 scenario (`S05`), `<cam>` the camera (`c029`) and `<tracker>` the lowercase Ultralytics name. `f<N>` in a run name means frames 1–N were evaluated, and `f<frame>` in an image name is a zero-padded 1-based frame index. A tracks file is a JSON array of `[frame, id, x, y, w, h, score, cls]` rows.

Git-ignored: `cache/`, model weights (`*.pt`, including `yolo26x.pt`), `.venv/`, `__pycache__/` and `.DS_Store`.

## Reorganization record

The 50 runs were executed on 2026-11-12 with the former `run.py`. They were then consolidated into the two scene files without re-running anything. Every setting and metric in the 50 original per-run JSONs was checked against the consolidated `runs` records: 1,413 checks with no mismatch. The `summary` values also matched the original summary JSONs. Detection caches were matched by SHA-256 at their new paths. All originals are kept in `cache/backup/`.

| Before | After |
| --- | --- |
| `run.py`, `tc_common.py`, `tc_tracker.py` | `track.py` (functions unchanged; adds the scene runner and JSON/CSV output) |
| `gen_cache.py` | `detect.py` (output moved to `cache/dets/yolo26x/`) |
| `inspect_frames.py`, `gen_c029_comparison.py` | `visualize.py` (`frames`, `id-switch`; output images are byte-identical) |
| `RESULTS.md` | `results/report.md` |
| `results/<SCENE>_<cam>[_f600]_<tracker>_f<N>.json` (50) | `runs` in `results/<SCENE>_results.json`; originals in `cache/backup/per_run/` |
| `results/S02_tracker_comparison_summary.json` | `cache/backup/S02_summary.json` |
| `results/section_932_combined_summary.json` | `cache/backup/S02_S05_summary.json` (reference values now in `track.py`) |
| `results/Archive.zip` | `cache/backup/Archive.zip` |
| `results/S05_<cam>_<tracker>_f1000_tracks.json` (30) | `cache/tracks/` |
| `results/S02_c009_bytetrack_f300{,_tracks}.json` | `cache/preliminary/` |
| `results/frames_inspect/f<frame>.jpg` | `cache/preliminary/S02_c009_bytetrack_f300/f<frame>.jpg` |
| `results/c029_comparison/cmp_f<frame>.jpg` | `results/figures/S05_c029_fasttrack_vs_tracktrack_f<frame>.jpg` |
| `../results/alt/dets/yolo26x/<SCENE>_<cam>.npy` | `cache/dets/yolo26x/<SCENE>_<cam>.npy` |
| `../results/alt/dets/yolo26x/S02_c009_f600.npy` | `cache/dets/yolo26x/S02_c009.npy` |
| `../results/alt/dets/yolo26x/stats_yolo26x_<SCENE>_<cam>_<N>_mac.json` | `cache/dets/yolo26x/<SCENE>_<cam>.json` |
| `../results/alt/dets/yolo26x/S02_c009.npy` (300 frames), `stats_yolo26x_S02_300_mac.json` | `cache/preliminary/S02_c009_f300.npy`, `.json` |

## Pending manual checks

- [ ] Owner: inspect `cache/preliminary/S02_c009_bytetrack_f300/` (ByteTrack on S02/c009, frames 1–299).
- [ ] Owner: inspect `results/figures/S05_c029_fasttrack_vs_tracktrack_*.jpg` (left FastTrack, right TrackTrack, cyan GT 510, magenta matched track).
