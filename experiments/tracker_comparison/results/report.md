# Section 9.3.2 — Tracker Comparison: Results

**Date:** 2026-11-12  
**Author:** Yoonji Choi (yc8571)  
**Branch:** `yoonji/tracker-comparison`  
**Data:** [`S02_results.json`](S02_results.json) and [`S05_results.json`](S05_results.json) (settings and every camera × tracker run) · [`tracker_comparison.csv`](tracker_comparison.csv) (scene summary), written by `track.py`. Paths below are relative to this `results/` directory.

---

## Scope

Five MTSC trackers evaluated on YOLO26x cached detections over two CityFlowV2
validation scenarios:

| Scenario | Cameras | Frames | GT tracks per camera |
|----------|---------|--------|----------------------|
| S02 | c006, c007, c008, c009 | 1–600 | 55, 35, 38, 59 |
| S05 | c010, c016, c020, c025, c029, c033 | 1–1000 | 8, 24, 17, 23, 27, 54 |

Trackers: **ByteTrack, BoT-SORT, OC-SORT, FastTrack, TrackTrack**

The S05 camera subset matches the rfdetr-b camera list used in the authoritative
source run (`alt2_track_offline.py --subset-from rfdetr-b`, commit f38b08f),
verified by reading `stats_rfdetr-b_S05_1000.json` from the commit tree.

---

## Environment

| Setting | This run | Source run |
|---------|----------|-----------|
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
| GMC (img=None) | disabled (static CCTV) | disabled |

The only deliberate difference from the source run is MPS/float32/batch=1 vs
CUDA/FP16/batch=8 for detection caching. All tracker parameters, evaluation rules,
and aggregation logic are identical.

---

## Aggregation method

Confirmed from source (`alt2_track_offline.py` at f38b08f):

```python
agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
```

- `idf1`, `idp`, `idr`, `recall`, `pred_ids_per_gt_track`: **arithmetic mean** across cameras
- `num_switches`: **sum** across cameras

This is exactly the aggregation used in this document.

---

## Number verification

All figures were cross-checked: per-camera runs → arithmetic mean (IDF1) and
sum (ID switches) → matches the `summary` blocks of `S02_results.json` / `S05_results.json` exactly.

Example S02 check for ByteTrack:  
per-cam IDF1 = [0.9638, 0.9747, 0.9482, 0.9528], mean = **0.9599** ✓  
per-cam sw  = [4, 2, 5, 7], sum = **18** ✓

---

## S02 Results (4 cameras × 600 frames)

### Reproduction

| Tracker    | IDF1   | IDP    | IDR    | Recall | ID-sw | IDs/GT¹ | ms/f² |
|------------|--------|--------|--------|--------|-------|---------|-------|
| ByteTrack  | 0.9599 | 0.9714 | 0.9487 | 0.9636 |    18 |  1.0869 |  2.62 |
| BoT-SORT   | 0.9831 | 0.9806 | 0.9856 | 0.9914 |    15 |  1.0565 |  2.48 |
| OC-SORT    | 0.9609 | 0.9716 | 0.9505 | 0.9625 |    16 |  1.0542 |  3.26 |
| FastTrack  | 0.9712 | 0.9844 | 0.9584 | 0.9642 |    14 |  1.0661 |  2.77 |
| TrackTrack | 0.9842 | 0.9968 | 0.9719 | 0.9728 |     1 |  1.0046 |  2.51 |

¹ `pred_ids_per_gt_track`: mean predicted IDs assigned per GT vehicle track (fragmentation).  
² Mac M2 CPU, tracker loop only (excludes detection time).

### Comparison with source (CUDA FP16, f38b08f)

| Tracker    | Source IDF1 | Repro IDF1 | Δ IDF1  | Src sw | Repro sw | Δsw |
|------------|-------------|------------|---------|--------|----------|-----|
| ByteTrack  |      0.9614 |     0.9599 | -0.0016 |     19 |       18 |  -1 |
| BoT-SORT   |      0.9836 |     0.9831 | -0.0005 |     15 |       15 |   0 |
| OC-SORT    |      0.9607 |     0.9609 | +0.0003 |     17 |       16 |  -1 |
| FastTrack  |      0.9742 |     0.9712 | -0.0031 |     15 |       14 |  -1 |
| TrackTrack |      0.9830 |     0.9842 | +0.0012 |      1 |        1 |   0 |

**Max |ΔIDF1| = 0.003.** The direction is not uniform (some improve, some degrade),
so this cannot be attributed to a single cause. A plausible contributing factor is
that float32 and FP16 produce slightly different detection box coordinates, which
propagate to tracking and evaluation decisions; this was not verified per-frame.

### Per-camera breakdown (S02)

| Cam  | GT-trk | ByteTrack | BoT-SORT | OC-SORT | FastTrack | TrackTrack |
|------|--------|-----------|----------|---------|-----------|------------|
| c006 | 55 | 0.9638 (sw=4) | 0.9757 (sw=5) | 0.9675 (sw=4) | 0.9759 (sw=1) | 0.9805 (sw=1) |
| c007 | 35 | 0.9747 (sw=2) | 0.9916 (sw=2) | 0.9755 (sw=1) | 0.9762 (sw=1) | 0.9890 (sw=0) |
| c008 | 38 | 0.9482 (sw=5) | 0.9928 (sw=1) | 0.9451 (sw=3) | 0.9769 (sw=5) | 0.9905 (sw=0) |
| c009 | 59 | 0.9528 (sw=7) | 0.9723 (sw=7) | 0.9556 (sw=8) | 0.9556 (sw=7) | 0.9766 (sw=0) |

---

## S05 Results (6 cameras × 1000 frames)

### Reproduction

| Tracker    | IDF1   | IDP    | IDR    | Recall | ID-sw | IDs/GT | ms/f |
|------------|--------|--------|--------|--------|-------|--------|------|
| ByteTrack  | 0.9221 | 0.9016 | 0.9442 | 0.9902 |    56 | 1.2304 | 1.98 |
| BoT-SORT   | 0.9443 | 0.9234 | 0.9667 | 0.9924 |    35 | 1.1645 | 2.10 |
| OC-SORT    | 0.9227 | 0.9056 | 0.9409 | 0.9856 |    52 | 1.1751 | 3.06 |
| FastTrack  | 0.9549 | 0.9456 | 0.9648 | 0.9941 |    22 | 1.1216 | 2.58 |
| TrackTrack | 0.9373 | 0.9450 | 0.9306 | 0.9682 |    21 | 1.1154 | 2.38 |

### Comparison with source (CUDA FP16, f38b08f)

| Tracker    | Source IDF1 | Repro IDF1 | Δ IDF1  | Src sw | Repro sw | Δsw |
|------------|-------------|------------|---------|--------|----------|-----|
| ByteTrack  |      0.9288 |     0.9221 | -0.0067 |     49 |       56 |  +7 |
| BoT-SORT   |      0.9460 |     0.9443 | -0.0017 |     29 |       35 |  +6 |
| OC-SORT    |      0.9351 |     0.9227 | -0.0125 |     45 |       52 |  +7 |
| FastTrack  |      0.9459 |     0.9549 | +0.0090 |     27 |       22 |  -5 |
| TrackTrack |      0.9385 |     0.9373 | -0.0011 |     21 |       21 |   0 |

**Max |ΔIDF1| = 0.013 (OC-SORT).** S05 discrepancies are larger than S02. The direction
is inconsistent across trackers — OC-SORT degrades by 0.013 while FastTrack improves
by 0.009 — ruling out a simple float32-is-worse-than-FP16 explanation.

Possible contributing factors (not verified per-frame):
- Float32 vs FP16 produces different detection box coordinates. In 1000-frame sequences,
  small differences in a few critical detections (re-identification after occlusion) can
  flip which track gets associated and may accumulate more than in 600-frame S02 sequences.
- Tracker-specific sensitivity: OC-SORT re-identifies tracks using IoU after a gap;
  marginal IoU differences near the 0.3 threshold could affect whether a re-identification
  succeeds or fails. FastTrack may be less sensitive to this.

These are plausible explanations. Per-frame comparison between this run and the source
would be required to establish the actual cause.

### Per-camera breakdown (S05)

| Cam  | GT-trk | Det/f | ByteTrack | BoT-SORT | OC-SORT | FastTrack | TrackTrack |
|------|--------|-------|-----------|----------|---------|-----------|------------|
| c010 |  8 | 12.8 | 0.9643(0) | 0.9599(2) | 0.9611(0) | 0.9785(2) | 0.9945(0) |
| c016 | 24 |  8.5 | 0.9403(8) | 0.9751(9) | 0.9607(12)| 0.9937(2) | 0.9668(1) |
| c020 | 17 | 15.2 | 0.9465(2) | 0.9472(2) | 0.9479(2) | 1.0000(0) | 0.9964(1) |
| c025 | 23 | 19.4 | 0.9402(13)| 0.9752(3) | 0.9390(6) | 0.9888(4) | 0.9702(1) |
| c029 | 27 | 25.7 | 0.8136(9) | 0.8757(5) | 0.8513(8) | 0.8159(7) | 0.7904(10)|
| c033 | 54 | 19.1 | 0.9280(24)| 0.9327(14)| 0.8759(24)| 0.9524(7) | 0.9058(8) |

**Observed:** c029 has the lowest IDF1 for all five trackers (0.790–0.876). c033 is
the second most difficult (OC-SORT 0.876, TrackTrack 0.906). What is measured:
c029 has 25.7 det/frame (highest in S05), 27 GT tracks over 1000 frames. c033 has
the most GT tracks (54). Whether the low IDF1 at c029 is primarily driven by
detection density, occlusion, scene layout, or tracker parameters was not determined
from metrics alone; see the c029 failure example below.

**TrackTrack on c029:** IDF1 = 0.790 — the lowest single-camera score in this entire
experiment. TrackTrack leads all trackers on S02 (IDF1 0.984, 1 switch) but records
the worst score and most switches (10) on c029.

---

## Accuracy summary (IDF1 ranking)

**S02:**  
TrackTrack (0.984) > BoT-SORT (0.983) > FastTrack (0.971) > OC-SORT (0.961) > ByteTrack (0.960)

**S05:**  
FastTrack (0.955) > BoT-SORT (0.944) > TrackTrack (0.937) > OC-SORT (0.923) ≈ ByteTrack (0.922)

---

## ID switches and fragmentation

`ID-sw` = sum across cameras. `IDs/GT` = mean predicted IDs per GT vehicle track
(fragmentation; 1.0 = one ID per vehicle, >1.0 = ID splits or respawns).

| Tracker    | S02 sw | S05 sw | S02 IDs/GT | S05 IDs/GT |
|------------|--------|--------|-----------|-----------|
| ByteTrack  |     18 |     56 |    1.0869 |    1.2304 |
| BoT-SORT   |     15 |     35 |    1.0565 |    1.1645 |
| OC-SORT    |     16 |     52 |    1.0542 |    1.1751 |
| FastTrack  |     14 |     22 |    1.0661 |    1.1216 |
| TrackTrack |      1 |     21 |    1.0046 |    1.1154 |

TrackTrack has by far the fewest S02 switches (1) and lowest fragmentation (1.005),
consistent with its high S02 IDF1. On S05, its switch count rises to 21, matching
the FastTrack level. FastTrack has the best fragmentation on S05 (IDs/GT = 1.122)
and the fewest total S05 switches.

---

## Runtime

Measured per run (`ms_per_frame_this_machine` in result JSONs), mean across cameras.
Excludes detection time; tracker loop runs CPU-only on both platforms.

| Tracker    | S02 ms/f (mac) | S05 ms/f (mac) | HPC CPU ms/f¹ |
|------------|----------------|----------------|----------------|
| ByteTrack  |           2.62 |           1.98 |           0.95 |
| BoT-SORT   |           2.48 |           2.10 |           0.91 |
| OC-SORT    |           3.26 |           3.06 |           1.69 |
| FastTrack  |           2.77 |           2.58 |           1.18 |
| TrackTrack |           2.51 |           2.38 |           1.07 |

¹ Source: `alt2b_tracker_speed.json` at f38b08f (S05 × 1000 frames, CPU on HPC).

Mac M2 is 2–3× slower than HPC CPU in absolute terms. The relative ordering is
preserved across platforms: OC-SORT is the slowest on both; BoT-SORT and ByteTrack
are the fastest.

---

## c029 failure example: GT track 510 identity switch

**Comparison frames:** `figures/S05_c029_fasttrack_vs_tracktrack_f*.jpg`  
(Left = FastTrack, Right = TrackTrack; cyan box = GT track 510; magenta border = predicted match)

**What the data shows (not a hypothesis):**

GT track 510 is annotated in two segments: frames 227–285 and 429–447 (144-frame gap).

- **FastTrack:** assigns ID 290 in frames 227–285, then at frame 429 (after the gap)
  still assigns ID 290 to GT 510. Result: 1 predicted ID covers GT 510 → no contribution
  to ID-switch count for this vehicle.

- **TrackTrack:** assigns ID 22 in frames 227–285, then at frame 429 assigns a new ID 31
  to GT 510. Result: 2 predicted IDs cover GT 510 → counted as 1 ID switch.

This is one of 10 ID switches recorded for TrackTrack on c029 (FastTrack: 7 switches).

**What this does not show:** Whether the FastTrack ID 290 track maintained continuous
spatial coverage during the 144-frame gap (frames 286–428) cannot be confirmed from
the track file alone — GT 510 has no annotations in that interval, so there is no
ground truth to match against. The difference observed in the annotated segments is real
and directly explains one ID switch event.

**Window selection:** Frame 429 is the first GT annotation after the gap; frames
275/285 were chosen as representative before-gap frames, not to maximize visible
difference. This is the first GT track in this dataset where TrackTrack shows more IDs
than FastTrack and both have good IoU matches.

---

## Supported recommendation

**Disclosure:** This recommendation was formed after observing both S02 and S05 results.
It is based solely on this experiment (YOLO26x detections, default tracker parameters,
CityFlowV2 validation sequences).

Based on these results:

1. **FastTrack** performed best on S05 in this comparison (IDF1 0.955, 22 switches)
   and 2nd on S02 (IDF1 0.971). Its performance is the most consistent across both
   scenarios and both easy and difficult cameras.

2. **BoT-SORT** is a strong alternative: 2nd on S05, highest S02 IDF1 after TrackTrack,
   comparable runtime to ByteTrack.

3. **TrackTrack** dominates simple scenes (S02 IDF1 0.984, 1 switch) but has the worst
   single-camera score in the experiment (c029 IDF1 0.790) and the worst fragmentation
   on that camera (IDs/GT = 1.40, 10 switches). Whether this reflects a fundamental
   limitation or a parameter sensitivity (e.g., track buffer length) was not investigated.

4. **ByteTrack** and **OC-SORT** are consistently outperformed on IDF1 and fragmentation
   by FastTrack and BoT-SORT across both scenarios.

Caveats: (a) default tracker parameters were used throughout — tuning may change rankings;
(b) only YOLO26x detections were tested — rankings may differ with other detectors;
(c) runtime is from a single Mac M2 run per camera, not a stable average.

---

## Limitations and remaining manual checks

**Manual inspections needed (owner to confirm):**

- [ ] `../cache/preliminary/S02_c009_bytetrack_f300/` (local, Git-ignored) — 5 annotated frames (ByteTrack on S02/c009,
  frames 1, 50, 100, 200, 299). Not yet inspected by owner.

- [ ] `figures/S05_c029_fasttrack_vs_tracktrack_f0275.jpg`, `_f0285.jpg`, `_f0429.jpg`,
  `_f0443.jpg` — FastTrack vs TrackTrack side-by-side for GT 510 ID switch.
  Left=FastTrack, Right=TrackTrack. Confirm that the cyan GT box and magenta match
  highlight the subject vehicle correctly.

**Known gaps:**

- **c029 and c033 low scores uncharacterized beyond metrics:** The cause of low IDF1 at
  c029 (all trackers ≤ 0.876) was not confirmed by visual inspection. The only
  per-frame evidence is the GT 510 comparison above. Full characterization would
  require inspecting additional ID switch events.

- **FastTrack high unique-ID count on c029:** FastTrack spawns 142 unique predicted IDs
  for 27 GT vehicles on c029. Many are short-lived false positive tracks (consistent
  with low-confidence detection threshold conf=0.1) that do not match any GT track.
  These do not affect IDF1 (GT-masked evaluation drops unmatched predictions) but
  are visible as many colored boxes in annotated frames.

- **Source comparison on S05 (Δ up to 0.013):** Exact cause not established; per-frame
  analysis of detection differences between this run and the source was not performed.

- **Tracker hyperparameters:** Default ultralytics parameters were used. Tuning
  track_buffer or match_thresh could change relative rankings, particularly for
  TrackTrack on long-occlusion scenes.
