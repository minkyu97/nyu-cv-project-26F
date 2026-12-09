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
- Full-length results for all cameras of S01–S05 are in Section 11.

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

Window selection: frame 429 is the first GT annotation after the gap; frames 275 and 285 were chosen as representative before-gap frames, not to maximize the visible difference. GT 510 is shown as an example of an ID switch.

## 8. Conclusions

These conclusions were formed after looking at both the S02 and S05 results. They rest only on this experiment (YOLO26x detections, default tracker parameters, CityFlowV2 validation sequences).

1. **S02:** TrackTrack is best (IDF1 0.984, 1 ID switch).
2. **S05:** FastTrack is best (IDF1 0.955, 22 ID switches). On S02 it is 3rd (0.971).
3. **BoT-SORT** is 2nd on both scenarios (S02 0.983, S05 0.944), which makes it the most stable of the five across S02 and S05. It also has the highest IDF1 on c029 (0.876).
4. **TrackTrack** is weakest on c029: IDF1 0.790 (the lowest single-camera score in the experiment), 10 ID switches and IDs/GT = 1.40. Whether this reflects a fundamental limitation or a parameter sensitivity (e.g., track buffer length) was not investigated.

Full-length results for all cameras of S01–S05 are in Section 11.

Caveats: (a) default tracker parameters were used throughout, and tuning may change the rankings; (b) only YOLO26x detections were tested, and rankings may differ with other detectors; (c) runtime comes from a single M2 run per camera, not a stable average.

## 9. Limitations

- **Two scenarios only.** S02 and S05 are evaluated on camera subsets and the first 600/1000 frames. Full-length results for all cameras of S01–S05 are in Section 11.
- **c029 and c033 low scores are characterized only by metrics.** The cause of the low IDF1 on c029 (all trackers ≤ 0.876) was not confirmed by visual inspection. The only per-frame evidence is the GT 510 example; full characterization would require inspecting more ID-switch events.
- **FastTrack's many unique IDs on c029.** FastTrack creates 142 unique predicted IDs for 27 GT vehicles on c029 (counted from the saved tracks). Many are short-lived tracks on detections that match no GT vehicle (consistent with conf ≥ 0.1). GT masking drops them, so they do not affect IDF1, but they appear as many colored boxes in the figures.
- **Source-run differences on S05 (Δ up to 0.013).** The exact cause is not established; detection differences between this run and the source run were not analysed per frame.
- **Tracker hyperparameters.** Ultralytics defaults were used. Tuning `track_buffer` or `match_thresh` could change the rankings, particularly for TrackTrack on long-occlusion scenes.
- **Provenance of the committed results.** The 50 runs were made with an earlier version of the runner and consolidated into the scene files without re-running, so the files have no `invocations` entries and the detection stats lack `actual_device` and the weights' SHA-256. S02 was re-run end to end with the current `track.py`; the result matched the committed `results/S02_results.json` apart from timing fields.

## 10. Selection rule (full run)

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

## 11. Full run results (S01–S05)

**Conclusion.**

- **The pipeline tracker is decided in [`experiments/detector_tracker_search`](../detector_tracker_search/README.md) (#11), not here.** #11 chose YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40 by photo-search mAP on S02. The NMS 0.40 results of this comparison (run C) agree with it: BoT-SORT ranks first on both macro and pooled IDF1.
- **Default detections (run A): TrackTrack.** The pre-registered selection rule (Section 10) was applied to run A only. A uses YOLO26x float32 detections, batch 1, with no extra NMS. TrackTrack ranks first on macro IDF1 and is selected on the tie-break (mean IDs/GT), not on a significant IDF1 lead over FastTrack.
- **This result depends on running without NMS.** Under #11's pipeline conditions (run C: fp16, batch 8, class-agnostic NMS at IoU 0.40 before tracking), **BoT-SORT ranks first on both macro and pooled IDF1**. TrackTrack − BoT-SORT is −0.0143 macro IDF1, 95% CI [−0.0203, −0.0087]. This agrees with the choice of #11 (main, `fd36099`, `experiments/detector_tracker_search`), whose photo-search mAP rule chose YOLO26x + BoT-SORT with NMS 0.40.
- **Runs B and C are descriptive.** No selection was made on them. Their `selection.json` files in `results/full_nms040/` and `results/full_fp16b8_nms040/` were written with `summarize_full.py --descriptive`: `"status": "descriptive"`, `"selected": null`, `"decided_by": null` and a note that no selection was made. Every numeric field is unchanged from the first version of these files. Their `figures/macro_idf1_ci.png` were regenerated with it and no longer label a tracker "(selected)"; the plotted values are unchanged. See Section 11.6.

Setup of run A:

| Item | Value |
| --- | --- |
| Run | `run_full.sh` at commit `768efad` (now `b16ddbe`, Section 11.8), on 2026-12-02 |
| Coverage | All 59 cameras of S01–S05, full video length (210–4,299 frames per camera) |
| Detections | YOLO26x, CUDA float32, batch 1, RTX 2080 Ti |
| Tracking | CPU, Ultralytics default parameters, GT-masked evaluation at IoU 0.3 |
| Summary | `summarize_full.py`, which writes [`results/full/summary.csv`](results/full/summary.csv), [`results/full/selection.json`](results/full/selection.json) and [`results/full/figures/macro_idf1_ci.png`](results/full/figures/macro_idf1_ci.png). Per-camera results are in `results/full/<S>/<cam>_results.json`. |

### 11.1 Per scenario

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

### 11.2 Rankings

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

### 11.3 Bootstrap CI and tie rule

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

### 11.4 Sample run vs full run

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

### 11.5 Per-camera analysis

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

- In the 1000-frame sample, TrackTrack was the weakest tracker on S05/c029 (IDF1 0.790; see Sections 4.2 and 7).
- Over the full video (3,545 frames), TrackTrack leads FastTrack on S05/c029 by 0.0225 (0.8431 vs 0.8206). BoT-SORT wins the camera with 0.8475.
- The camera ID c029 also exists in S04, a different 260-frame video. TrackTrack wins there with 0.9036.

### 11.6 NMS 0.40 variants (B and C, descriptive)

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

### 11.7 Caveats

- **S05 is no longer held out.** S05 (and S02) are CityFlowV2 validation scenarios, and both were used for this selection. Tracking results on S05 can no longer serve as a held-out estimate for the selected tracker.
- **Default tracker parameters.** Only Ultralytics defaults and only YOLO26x detections were used.
- **ms/frame is noisy.** It was measured on a shared server where other users' jobs were running, so it is not a benchmark.

### 11.8 Recorded commit hashes

The `git_commit` fields in the committed results name commits from before the branch history was rewritten. The rewrite only removed `Co-Authored-By` trailers from the commit messages. Each recorded commit has an equivalent on the branch with the same tree. `git diff` between each pair shows no change in `run_full.sh`, `track.py`, `detect.py` or `summarize_full.py`, nor in any other file. The original commits are kept on origin under the tag **`tracker-full-run-recorded`** (at `d7d5e53`, which contains the other three).

| Recorded hash | Equivalent on the branch | Commit | Recorded in |
| --- | --- | --- | --- |
| `768efad` | `b16ddbe` | Add full-length tracker run script | `results/full/`: `run_info.git_commit` (59 cameras) and `detection.git_commit` (5 cameras); `results/full_nms040/`: the detection record of the reused run A caches (5 cameras) |
| `7030d88` | `16fe5bb` | Document the selection rule | `results/full/`: `detection.git_commit` (54 cameras) and `selection.json`; `results/full_nms040/`: the detection record of the reused run A caches (54 cameras) |
| `6324960` | `9b67949` | Add full-run results and the selection summary | (commit of the run A results) |
| `d7d5e53` | `10a7502` | Document full-run results and per-camera analysis | `results/full_nms040/` and `results/full_fp16b8_nms040/`: `run_info.git_commit` (59 cameras each) |

**Run A records two hashes.** In 54 of the 59 cameras, `run_info.git_commit` is `768efad` but `detection.git_commit` is `7030d88`, because the selection-rule commit landed while the run was going. The two commits differ only in `README.md`, which shows that the selection rule (Section 10) was committed at 15:26 on 2026-12-02, before the summary: `results/full/selection.json` was generated at 17:30 and committed at 17:37.

## 12. Code and reproduction

| File | Role |
| --- | --- |
| [`detect.py`](detect.py) | Writes one camera's YOLO26x detection cache and stats (imgsz 640, conf ≥ 0.1, COCO classes 2/5/7, float32, batch size 1) to the Git-ignored `cache/dets/yolo26x/`. |
| [`track.py`](track.py) | Runs every camera × tracker pair of a scene on the caches, evaluates against GT, and writes `results/<SCENE>_results.json` and `results/tracker_comparison.csv`. |
| [`visualize.py`](visualize.py) | Draws the Section 7 figures into `results/figures/`. |
| [`run_full.sh`](run_full.sh) | Full run (Section 11): detection and the tracker grid for every camera of S01–S05 at full length, one results file per camera under `results/full/`. `--dets-dir`, `--out-dir` and `--no-detect` run the tracker grid on other caches (runs B and C). Ends with an exit check that no committed file under `results/` changed. |
| [`summarize_full.py`](summarize_full.py) | Applies the selection rule (Section 10) to a full-run directory and writes `summary.csv`, `selection.json` and the macro IDF1 CI figure. With `--descriptive` (runs B and C), `selection.json` records that no selection was made. |
| [`camera_features.py`](camera_features.py) | Per-camera features and the descriptive analysis of Section 11.5 (`results/full/analysis/`). |
| [`nms_filter.py`](nms_filter.py), [`detect_fp16b8.py`](detect_fp16b8.py) | Class-agnostic NMS 0.40 copies of the caches and fp16 batch-8 detection, reproducing #11 at `fd36099` (Section 11.6). |
| [`compare_variants.py`](compare_variants.py) | The A/B/C comparison of Section 11.6 (written to the Git-ignored `cache/variants/`). |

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
