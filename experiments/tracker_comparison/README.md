# Tracker comparison (§9.3.2)

This experiment compares five single-camera trackers on the same YOLO26x detection caches for CityFlowV2 (AI City Challenge 2022 Track 1): ByteTrack, BoT-SORT, OC-SORT, FastTrack and TrackTrack. The detector, tracker parameters and evaluation stay fixed, so only the tracker changes. It repeats the tracker grid of an earlier CUDA FP16 run of the same detector and trackers (values in `SOURCE_REFERENCE` in `track.py`; called the source run below) on new detection caches, in its own locked environment.

Runs: 2026-11-12, Apple M2. Author: Yoonji Choi (yc8571).

## 1. Summary

Setup: YOLO26x detections (Apple M2 MPS, float32, batch 1), Ultralytics default tracker settings, GT-masked evaluation at IoU 0.3. S02 uses c006–c009, frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033, frames 1–1,000.

| Tracker | S02 IDF1 | S02 ID-sw | S05 IDF1 | S05 ID-sw | S05 IDs/GT | S05 ms/frame (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 95.99% | 18 | 92.21% | 56 | 1.230 | 1.98 |
| BoT-SORT | 98.31% | 15 | 94.43% | 35 | 1.165 | 2.10 |
| OC-SORT | 96.09% | 16 | 92.27% | 52 | 1.175 | 3.06 |
| FastTrack | 97.12% | 14 | **95.49%** | 22 | 1.122 | 2.58 |
| TrackTrack | **98.42%** | **1** | 93.73% | **21** | **1.115** | 2.38 |

- **S02:** TrackTrack is best (IDF1 0.984, 1 ID switch).
- **S05:** FastTrack is best (IDF1 0.955, 22 ID switches). On S02 it is 3rd (0.971).
- **BoT-SORT** is 2nd on both scenarios (S02 0.983, S05 0.944), which makes it the most stable of the five across S02 and S05.
- **TrackTrack** is weakest on c029 (IDF1 0.790, the lowest single-camera score in the experiment).
- The final tracker choice will be made from the mean IDF1 over all scenarios S01–S05, which has not been run yet (Section 9).

Against the source CUDA FP16 run, |ΔIDF1| is at most 0.003 on S02 and at most 0.013 on S05 (OC-SORT −0.0125, FastTrack +0.0090). The S05 differences go in both directions, so they are not attributed to a single cause.

## 2. Setup

### 2.1 Environment

| Setting | This run | Source run |
| --- | --- | --- |
| Machine | MacBook M2, 8 GB unified | HPC, NVIDIA GPU |
| Detector device | Apple MPS | CUDA |
| Detector precision | float32 | FP16 (`half=True`) |
| Detector batch size | 1 | 8 |
| Tracker device | CPU | CPU |
| Python | 3.12 | 3.12 |
| ultralytics | 8.4.199 | 8.4.199 |
| motmetrics | 1.4.0 | 1.4.0 |
| IoU threshold | 0.3 | 0.3 |
| GT masking | enabled | enabled |
| GMC (`img=None`) | disabled (static CCTV) | disabled |

The only deliberate difference from the source run is MPS/float32/batch 1 vs CUDA/FP16/batch 8 for detection caching. All tracker parameters, evaluation rules and aggregation logic are the same.

### 2.2 Data

| Scenario | Cameras | Frames | GT tracks per camera |
| --- | --- | --- | --- |
| S02 | c006, c007, c008, c009 | 1–600 | 55, 35, 38, 59 |
| S05 | c010, c016, c020, c025, c029, c033 | 1–1000 | 8, 24, 17, 23, 27, 54 |

The camera subsets and frame ranges are the same as in the source run, so the scene means of the two runs can be compared directly.

### 2.3 Evaluation protocol

- Trackers are reset per camera and stepped on every frame 1..N, including frames without detections.
- `img=None` in `tracker.update()` disables global motion compensation, which suits static CCTV cameras.
- Matching uses IoU threshold 0.3, because CityFlowV2 GT boxes cover about twice the area of a tight box.
- GT masking: predictions that overlap no GT box at IoU ≥ 0.3 are dropped, because GT only annotates vehicles seen by at least two cameras.
- IDF1, IDP, IDR, recall and ID switches come from `motmetrics 1.4.0`.
  - `pred_ids_per_gt_track` (IDs/GT) is the mean number of predicted IDs matched to each GT track (fragmentation; 1.0 = one ID per vehicle).
  - `dominant_id_coverage` is the mean share of a GT track's frames covered by its most frequent predicted ID.
- `ms_per_frame_this_machine` times only the tracker loop (no detection), on the Apple M2 CPU.

### 2.4 Aggregation

The `summary` blocks of the results JSONs and the CSV use the same rule as the source run (`summarize_runs` in `track.py`):

```python
agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
```

- `num_switches` is summed over the cameras of a scene. `gt_tracks`, a count, is also summed.
- `idf1`, `idp`, `idr`, `recall`, `pred_ids_per_gt_track`, `dominant_id_coverage` and `ms_per_frame_this_machine` are unweighted means over cameras, so each camera has equal weight. They are not pooled over frames or GT tracks.
- Means are rounded to 6 decimals. `delta_idf1` is computed from the unrounded mean.
- `source_idf1` and `source_num_switches` are the scene values of the source run, stored in `SOURCE_REFERENCE` in `track.py`. They are only filled in when a tracker has results for the scene's full camera subset.

Every scene value in this document was recomputed from the per-camera `runs` records and matches the `summary` blocks. Example, S02 ByteTrack: per-camera IDF1 [0.9638, 0.9747, 0.9482, 0.9528], mean 0.9599; switches [4, 2, 5, 7], sum 18.

## 3. S02 results (4 cameras × 600 frames)

| Tracker | IDF1 | IDP | IDR | Recall | ID-sw | IDs/GT | ms/f (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 0.9599 | 0.9714 | 0.9487 | 0.9636 | 18 | 1.0869 | 2.62 |
| BoT-SORT | 0.9831 | 0.9806 | 0.9856 | 0.9914 | 15 | 1.0565 | 2.48 |
| OC-SORT | 0.9609 | 0.9716 | 0.9505 | 0.9625 | 16 | 1.0542 | 3.26 |
| FastTrack | 0.9712 | 0.9844 | 0.9584 | 0.9642 | 14 | 1.0661 | 2.77 |
| TrackTrack | 0.9842 | 0.9968 | 0.9719 | 0.9728 | 1 | 1.0046 | 2.51 |

IDF1 ranking: TrackTrack (0.984) > BoT-SORT (0.983) > FastTrack (0.971) > OC-SORT (0.961) > ByteTrack (0.960).

### 3.1 Comparison with the source run (CUDA FP16)

| Tracker | Source IDF1 | This run | Δ IDF1 | Source sw | This run | Δ sw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 0.9614 | 0.9599 | −0.0016 | 19 | 18 | −1 |
| BoT-SORT | 0.9836 | 0.9831 | −0.0005 | 15 | 15 | 0 |
| OC-SORT | 0.9607 | 0.9609 | +0.0003 | 17 | 16 | −1 |
| FastTrack | 0.9742 | 0.9712 | −0.0031 | 15 | 14 | −1 |
| TrackTrack | 0.9830 | 0.9842 | +0.0012 | 1 | 1 | 0 |

Max |ΔIDF1| = 0.003. The direction is not uniform, so this cannot be attributed to a single cause. A plausible contributing factor is that float32 and FP16 produce slightly different detection box coordinates, which propagate to tracking and evaluation decisions; this was not verified per frame.

### 3.2 Per-camera IDF1 (ID switches)

| Cam | GT tracks | ByteTrack | BoT-SORT | OC-SORT | FastTrack | TrackTrack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c006 | 55 | 0.9638 (4) | 0.9757 (5) | 0.9675 (4) | 0.9759 (1) | 0.9805 (1) |
| c007 | 35 | 0.9747 (2) | 0.9916 (2) | 0.9755 (1) | 0.9762 (1) | 0.9890 (0) |
| c008 | 38 | 0.9482 (5) | 0.9928 (1) | 0.9451 (3) | 0.9769 (5) | 0.9905 (0) |
| c009 | 59 | 0.9528 (7) | 0.9723 (7) | 0.9556 (8) | 0.9556 (7) | 0.9766 (0) |

## 4. S05 results (6 cameras × 1000 frames)

| Tracker | IDF1 | IDP | IDR | Recall | ID-sw | IDs/GT | ms/f (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 0.9221 | 0.9016 | 0.9442 | 0.9902 | 56 | 1.2304 | 1.98 |
| BoT-SORT | 0.9443 | 0.9234 | 0.9667 | 0.9924 | 35 | 1.1645 | 2.10 |
| OC-SORT | 0.9227 | 0.9056 | 0.9409 | 0.9856 | 52 | 1.1751 | 3.06 |
| FastTrack | 0.9549 | 0.9456 | 0.9648 | 0.9941 | 22 | 1.1216 | 2.58 |
| TrackTrack | 0.9373 | 0.9450 | 0.9306 | 0.9682 | 21 | 1.1154 | 2.38 |

IDF1 ranking: FastTrack (0.955) > BoT-SORT (0.944) > TrackTrack (0.937) > OC-SORT (0.923) ≈ ByteTrack (0.922).

### 4.1 Comparison with the source run (CUDA FP16)

| Tracker | Source IDF1 | This run | Δ IDF1 | Source sw | This run | Δ sw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 0.9288 | 0.9221 | −0.0067 | 49 | 56 | +7 |
| BoT-SORT | 0.9460 | 0.9443 | −0.0017 | 29 | 35 | +6 |
| OC-SORT | 0.9351 | 0.9227 | −0.0125 | 45 | 52 | +7 |
| FastTrack | 0.9459 | 0.9549 | +0.0090 | 27 | 22 | −5 |
| TrackTrack | 0.9385 | 0.9373 | −0.0011 | 21 | 21 | 0 |

Max |ΔIDF1| = 0.013 (OC-SORT). The S05 differences are larger than on S02, and their direction differs between trackers: OC-SORT drops by 0.013 while FastTrack gains 0.009. This rules out a simple "float32 is worse than FP16" explanation.

Possible contributing factors (not verified per frame):

- Float32 and FP16 produce different detection box coordinates. In 1000-frame sequences, small differences in a few critical detections (re-association after occlusion) can flip which track gets associated, and may accumulate more than in the 600-frame S02 sequences.
- Tracker-specific sensitivity: OC-SORT re-associates tracks using IoU after a gap, so marginal IoU differences near the 0.3 threshold could decide whether a re-association succeeds. FastTrack may be less sensitive to this.

A per-frame comparison between this run and the source run would be needed to establish the actual cause.

### 4.2 Per-camera IDF1 (ID switches)

| Cam | GT tracks | Det/frame | ByteTrack | BoT-SORT | OC-SORT | FastTrack | TrackTrack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c010 | 8 | 12.8 | 0.9643 (0) | 0.9599 (2) | 0.9611 (0) | 0.9785 (2) | 0.9945 (0) |
| c016 | 24 | 8.5 | 0.9403 (8) | 0.9751 (9) | 0.9607 (12) | 0.9937 (2) | 0.9668 (1) |
| c020 | 17 | 15.2 | 0.9465 (2) | 0.9472 (2) | 0.9479 (2) | 1.0000 (0) | 0.9964 (1) |
| c025 | 23 | 19.4 | 0.9402 (13) | 0.9752 (3) | 0.9390 (6) | 0.9888 (4) | 0.9702 (1) |
| c029 | 27 | 25.7 | 0.8136 (9) | 0.8757 (5) | 0.8513 (8) | 0.8159 (7) | 0.7904 (10) |
| c033 | 54 | 19.1 | 0.9280 (24) | 0.9327 (14) | 0.8759 (24) | 0.9524 (7) | 0.9058 (8) |

c029 has the lowest IDF1 for all five trackers (0.790–0.876), and c033 is the second lowest for all five (OC-SORT 0.876, TrackTrack 0.906). c029 has the most detections per frame in S05 (25.7) and 27 GT tracks; c033 has the most GT tracks (54). The metrics alone do not show whether the low IDF1 at c029 comes mainly from detection density, occlusion, scene layout or tracker parameters; see the example in Section 7.

On c029, BoT-SORT is best (0.876), followed by OC-SORT (0.851), FastTrack (0.816), ByteTrack (0.814) and TrackTrack (0.790). TrackTrack, which leads S02 (IDF1 0.984, 1 switch), has the lowest single-camera score of the experiment and the most switches (10) on c029.

## 5. ID switches and fragmentation

ID-sw is the sum over cameras; IDs/GT is the mean over cameras.

| Tracker | S02 sw | S05 sw | S02 IDs/GT | S05 IDs/GT |
| --- | ---: | ---: | ---: | ---: |
| ByteTrack | 18 | 56 | 1.0869 | 1.2304 |
| BoT-SORT | 15 | 35 | 1.0565 | 1.1645 |
| OC-SORT | 16 | 52 | 1.0542 | 1.1751 |
| FastTrack | 14 | 22 | 1.0661 | 1.1216 |
| TrackTrack | 1 | 21 | 1.0046 | 1.1154 |

TrackTrack has by far the fewest S02 switches (1) and the lowest fragmentation (1.005), consistent with its high S02 IDF1. On S05 it still has the fewest switches (21) and the lowest fragmentation (IDs/GT = 1.115), with FastTrack close behind (22 switches, IDs/GT = 1.122).

## 6. Runtime

Mean `ms_per_frame_this_machine` over cameras. Detection time is excluded; the tracker loop runs on the CPU on both platforms.

| Tracker | S02 ms/f (M2) | S05 ms/f (M2) | S05 ms/f (HPC CPU)¹ |
| --- | ---: | ---: | ---: |
| ByteTrack | 2.62 | 1.98 | 0.95 |
| BoT-SORT | 2.48 | 2.10 | 0.91 |
| OC-SORT | 3.26 | 3.06 | 1.69 |
| FastTrack | 2.77 | 2.58 | 1.18 |
| TrackTrack | 2.51 | 2.38 | 1.07 |

¹ Measured in the source run (S05 × 1000 frames, CPU on HPC).

On S05 the M2 is 1.8–2.3× slower than the HPC CPU. OC-SORT is the slowest in all three columns. On S05, ByteTrack and BoT-SORT are the two fastest on both machines (M2: ByteTrack 1.98, BoT-SORT 2.10; HPC: BoT-SORT 0.91, ByteTrack 0.95). On S02 (M2) the order differs: BoT-SORT (2.48) < TrackTrack (2.51) < ByteTrack (2.62). Each value comes from a single run per camera (caveat (c) in Section 8).

## 7. c029 failure example: GT track 510 identity switch

Figures: `results/figures/S05_c029_fasttrack_vs_tracktrack_f{0275,0285,0429,0443}.jpg`. Left = FastTrack, right = TrackTrack; cyan box = GT track 510; magenta border = the track with the highest IoU (≥ 0.3) against GT 510.

![GT 510 after the gap, frame 429](results/figures/S05_c029_fasttrack_vs_tracktrack_f0429.jpg)

What the data shows: GT track 510 is annotated in two segments, frames 227–285 and 429–447 (a 144-frame gap).

- **FastTrack** assigns ID 290 in frames 227–285 and still assigns ID 290 to GT 510 at frame 429, after the gap. One predicted ID covers GT 510, so this vehicle adds no ID switch.
- **TrackTrack** assigns ID 22 in frames 227–285 and a new ID 31 at frame 429. Two predicted IDs cover GT 510, which counts as one ID switch.

This is one of the 10 ID switches of TrackTrack on c029 (FastTrack: 7).

What this does not show: whether FastTrack's ID 290 kept continuous spatial coverage during the gap (frames 286–428). GT 510 has no annotations there, so there is nothing to match against. The difference in the annotated segments is real and directly explains one ID switch.

Window selection: frame 429 is the first GT annotation after the gap; frames 275 and 285 were chosen as representative before-gap frames, not to maximize the visible difference. This is the first GT track in this dataset where TrackTrack shows more IDs than FastTrack and both have good IoU matches.

## 8. Conclusions

These conclusions were formed after looking at both the S02 and S05 results. They rest only on this experiment (YOLO26x detections, default tracker parameters, CityFlowV2 validation sequences).

1. **S02:** TrackTrack is best (IDF1 0.984, 1 ID switch).
2. **S05:** FastTrack is best (IDF1 0.955, 22 ID switches). On S02 it is 3rd (0.971).
3. **BoT-SORT** is 2nd on both scenarios (S02 0.983, S05 0.944), which makes it the most stable of the five across S02 and S05. It also has the highest IDF1 on c029 (0.876).
4. **TrackTrack** is weakest on c029: IDF1 0.790 (the lowest single-camera score in the experiment), 10 ID switches and IDs/GT = 1.40. Whether this reflects a fundamental limitation or a parameter sensitivity (e.g., track buffer length) was not investigated.

The final tracker choice will be made from the mean IDF1 over all scenarios S01–S05, which has not been run yet.

Caveats: (a) default tracker parameters were used throughout, and tuning may change the rankings; (b) only YOLO26x detections were tested, and rankings may differ with other detectors; (c) runtime comes from a single M2 run per camera, not a stable average.

## 9. Limitations

- **Two scenarios only.** S02 and S05 are evaluated on camera subsets and the first 600/1000 frames. The final choice needs the S01–S05 mean IDF1 (Section 8).
- **c029 and c033 low scores are characterized only by metrics.** The cause of the low IDF1 on c029 (all trackers ≤ 0.876) was not confirmed by visual inspection. The only per-frame evidence is the GT 510 example; full characterization would require inspecting more ID-switch events.
- **FastTrack's many unique IDs on c029.** FastTrack creates 142 unique predicted IDs for 27 GT vehicles on c029 (counted from the saved tracks). Many are short-lived tracks on detections that match no GT vehicle (consistent with conf ≥ 0.1). GT masking drops them, so they do not affect IDF1, but they appear as many colored boxes in the figures.
- **Source-run differences on S05 (Δ up to 0.013).** The exact cause is not established; detection differences between this run and the source run were not analysed per frame.
- **Tracker hyperparameters.** Ultralytics defaults were used. Tuning `track_buffer` or `match_thresh` could change the rankings, particularly for TrackTrack on long-occlusion scenes.
- **Provenance of the committed results.** The 50 runs were made with an earlier version of the runner and consolidated into the scene files without re-running, so the files have no `invocations` entries and the detection stats lack `actual_device` and the weights' SHA-256. S02 was re-run end to end with the current `track.py`; the result matched the committed `results/S02_results.json` apart from timing fields.

## 10. Code and reproduction

| File | Role |
| --- | --- |
| [`detect.py`](detect.py) | Writes one camera's YOLO26x detection cache and stats (imgsz 640, conf ≥ 0.1, COCO classes 2/5/7, float32, batch size 1) to the Git-ignored `cache/dets/yolo26x/`. |
| [`track.py`](track.py) | Runs every camera × tracker pair of a scene on the caches, evaluates against GT, and writes `results/<SCENE>_results.json` and `results/tracker_comparison.csv`. |
| [`visualize.py`](visualize.py) | Draws the Section 7 figures into `results/figures/`. |

The dataset is expected at `../../dataset/AICity22_Track1_MTMC_Tracking/` (or set `CITYFLOW_DATASET`). The environment is Python 3.12 with pinned `numpy==1.26.4`, `ultralytics==8.4.199`, `lap==0.5.13` and `motmetrics==1.4.0`. If `lap` fails to build on macOS ARM64, do not substitute `lapx`, because ByteTrack and BoT-SORT use its assignment solver. Build `lap` from source (`brew install gcc`) or run on a Linux machine instead. On CUDA, the locked torch build requires compute capability 7.5 or newer (check with `torch.cuda.get_arch_list()`).

```bash
cd experiments/tracker_comparison
uv sync --locked
uv run --locked python track.py --check-trackers   # five lines ending in OK

# 1. Detection caches
for c in c006 c007 c008 c009; do uv run --locked python detect.py --scen S02 --cam $c --max-frames 600; done
for c in c010 c016 c020 c025 c029 c033; do uv run --locked python detect.py --scen S05 --cam $c --max-frames 1000; done

# 2. Tracker grid -> results/S02_results.json, results/S05_results.json, results/tracker_comparison.csv
#    (existing results are not overwritten without --overwrite; use --out for a separate file)
uv run --locked python track.py --scene S02
uv run --locked python track.py --scene S05 --save-tracks

# 3. Section 7 figures -> results/figures/
uv run --locked python visualize.py id-switch
```
