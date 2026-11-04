# In-camera position cues for cross-camera linking (Alternative 7)

Related documents: `../poc-v2/route-analysis.md` (why route candidates are short), `REPORT.md` §6 (MTMC clustering), §9.5 (recommended architecture)

Script: `alt7_position_cues.py`. Results: `results/alt7_cue_model.json`, `results/alt7_position_cues_S02_full.json`, `results/alt7_position_cues_S05_1000.json`, `results/alt7_summary.json`. Figures: `results/figures/alt7_*.png`. Nothing in this report is applied to the demo server.

---

## 1. Summary

**Question.** The route candidates of the demo come from a cross-camera clustering that uses only Re-ID similarity and a camera-pair travel-time range (`../poc-v2/route-analysis.md`). This experiment tests whether the position of a vehicle inside each camera view improves the linking. The position is obtained from the box trajectory of each sighting and the calibration homography of each camera.

**Protocol.**
- **S04 (training):** position thresholds are fitted on its detected sightings only. The Re-ID model was trained on S04, so its appearance scores are not used there.
- **S02 (validation):** the combination with appearance is selected on S02.
- **S05 (demo index, test):** results are reported on S05 only. No value was tuned on S05.

**Results**
1. **Ground positions are usable only where the ground resolution is fine.**
   - Mapped through the homography, the bottom centre of a box has errors of tens to hundreds of metres in the far field. Same-vehicle pairs seen at the same time are 32 m apart (median) when a point is coarser than 1 m per pixel, and mostly 3–6 m apart below 0.4 m per pixel (§3.1).
   - Restricted to points of at most 0.4 m per pixel (46–57 % of the points), the cues are plausible: 93–98 % of the moving sightings have ground speeds of 3–90 km/h.
2. **The cues separate same and different vehicles that look alike.** Among pairs with Re-ID similarity ≥ 0.5, the AUC on S05 is:

   | Cue | AUC (S05) |
   |---|---|
   | Ground distance at the same time | 0.969 |
   | Exit–entry distance at a handover | 0.969 |
   | Heading towards the other camera | 0.954 |
   | Implied speed | 0.742 |
   | Re-ID similarity alone (for comparison) | 0.896 |

   On S02 (one intersection with queues) the heading cue is uninformative (0.421).
3. **As positive evidence the cues improve precision and recall together.** A bonus δ is added to the similarity of pairs whose positions strongly agree. Selected on S02 (τ 0.67, δ 0.15), the effect on S05 is:

   | Metric (S05) | Demo today | With the bonus |
   |---|---|---|
   | Pairwise F1 | 0.502 | 0.652 |
   | Pairwise precision | 0.681 | 0.686 |
   | Pairwise recall | 0.398 | 0.622 |
   | Route 1 correct | 0.615 | 0.667 |
   | Route camera recall | 0.490 | 0.586 |
   | Single-sighting share of tab 2 | 0.371 | 0.225 |

   Vehicle 345 is then covered by two pure routes with 7 and 2 cameras, instead of four routes, one of which joined its c017 sighting with three unlabelled sightings.
4. **As negative evidence (veto) the cues hurt.** The S04 thresholds veto 9 % of the true pairs on S04 but 17–22 % on S05 and S02. A veto acts as a cannot-link, so recall collapses (S05 0.398 → 0.239) without a precision gain on S05.
5. **Position does not replace the camera-pair time prior.** Without the prior (global window only), S05 F1 is 0.562 instead of 0.590 at the same settings, and route 1 drops to 0.552.
6. **Tab 3 re-ranking.** Accepting a sighting when the time prior passes *or* the positions strongly agree gives a small gain on S05: camera recall 0.638 → 0.646, correct sightings rejected per query 0.12 → 0.07, precision unchanged. A veto lowers recall here as well.

**Recommendation.**
- Adopt the bonus (τ 0.67, δ 0.15) for route clustering, and the "time prior or strong position agreement" rule for tab 3.
- Do not use the veto.
- The cost is small: ground trajectories and the cues of all 187 058 cross-camera pairs of the S05 demo index take about 1.5 s.

---

## 2. Method

### 2.1 Ground trajectories
1. **Projection.** For every frame of a sighting, the bottom centre of the box (the ground contact point) is mapped to (latitude, longitude) with the inverse of the GPS → image homography in `calibration.txt`, then to metres east and north of the camera centroid. Lens distortion is removed first where the calibration gives it (c035 in S05).
2. **Reliability.** The ground resolution of each point is the ground distance covered by one vertical pixel at that point (local scale of the inverse homography). Points coarser than **0.4 m per pixel** are discarded (§3.1). This removes the far field near the horizon, where one pixel of box error moves the point by metres.
3. **Smoothing.** A 5-point running median is applied to the remaining points.
4. **End points and headings.**
   - The entry and exit points are the medians of the first and last k reliable points (k ≤ 10), with their times.
   - The entry and exit headings are the motion directions over the next and previous k points.
   - A sighting with fewer than 3 reliable points has no position cues.

### 2.2 Pair cues
For a cross-camera pair of sightings:

| Kind | Condition | Cue |
|---|---|---|
| Simultaneous | The reliable parts overlap in time by ≥ 0.5 s (overlapping views) | Median ground distance at 10 common times |
| Handover | Time gap from the exit of the earlier to the entry of the later sighting ≤ 3 s | Exit–entry distance (speed is ill-defined for tiny gaps) |
| Sequential | Larger gap | Implied speed (exit–entry distance ÷ gap); cosine between the exit heading of the earlier sighting and the exit → entry direction, and the same for the entry heading of the later one |
| None | A sighting has no reliable points, or the views overlap in time but not with reliable points | No evidence |

Distances are straight lines, not road distances.

### 2.3 Cue model fitted on S04
`alt7_position_cues.py fit` uses the 554 cross-camera pairs of same-vehicle sightings in the S04 index:
- 268 sequential, 158 handover, 78 simultaneous and 50 without cues;
- vehicle identity from GT matching, as in the demo index.

| Verdict | Simultaneous | Handover | Sequential |
|---|---|---|---|
| **Veto** (keeps 95 % of the S04 same-vehicle pairs, per cue) | distance > 16.6 m | distance > 40.9 m | speed > 58.7 km/h, or a heading cosine < 0.839 |
| **Strong** (positive evidence) | distance ≤ 5.5 m (median) | distance ≤ 15.8 m (median) | speed ≤ 50.9 km/h (75th percentile) and both heading cosines ≥ 0.971 (25th percentile) |
| Neutral | otherwise | otherwise | otherwise, or heading undefined (vehicle barely moving or cameras < 5 m apart) |

On S04 itself these verdicts are:
- **same-vehicle pairs:** veto 9.0 %, strong 37.4 %;
- **different-vehicle pairs:** veto 80.1 %, strong 3.0 %.

### 2.4 Use in the clustering
- **Affinity.** The clustering of the demo (`arch_lib.cluster_tracklets`) is re-implemented with an affinity matrix in place of the similarity matrix S:

  **A = S + δ · strong − 2 · veto**

  - A strong pair is treated as if its similarity were higher by δ.
  - A vetoed pair can never seed a merge, and it drags the average linkage of any two groups that contain it below the threshold.
- **Unchanged parts.** Everything else stays as in the demo: seed pairs with A ≥ τ that pass the camera-pair time prior in either direction (`--time-prior either`), sorted by A; average linkage ≥ τ; no two time-overlapping members in one camera.
- **Sanity check.** With A = S and the settings of each index (τ 0.75, ordered prior), the re-implementation reproduces the stored routes exactly (S02: 115, S05: 91).

### 2.5 Use in tab 3
After the user confirms a sighting, the demo keeps the listed sightings that pass a check against the confirmed one. The default timeline then takes the best sighting per camera. The check is varied: time prior (ordered or either direction), with a position veto, or with "time prior **or** strong position agreement".

### 2.6 Data and protocol

| Index | Scenario role | Sightings | Built by |
|---|---|---|---|
| `cache/sighting_index/S04_full` | Training: position thresholds only | 405 (25 cameras, all 10 780 frames) | `../poc-v2/build_index.py --scen S04 --max-frames 3000` (for this experiment) |
| `cache/sighting_index/S02_full` | Validation: selection of τ and δ | 566 (4 cameras, full length) | hard link to `../poc-v2/index/S02_full` |
| `cache/sighting_index/S05_1000` | Test: demo index, reporting only | 634 (19 cameras × first 1000 frames) | hard link to `../poc-v2/index/S05_1000` |

All indexes use the demo's offline pipeline: YOLO26x, BoT-SORT, filters, fine-tuned SigLIP2-B.

- **Why S04 is used for position only.** The Re-ID model was trained on S01, S03 and S04 crops, so appearance similarities on S04 are optimistic. S04 is therefore used only for the position cues, which do not depend on the Re-ID model.
- **Selection rule.** Among the variants with the either-direction prior, choose the one with the highest pairwise F1 on S02, rounded to 0.01; ties are broken by precision. The grid is τ ∈ {0.70, 0.67, 0.65}, δ ∈ {0, 0.03, …, 0.20} and veto on/off. The selected values (τ 0.67, δ 0.15) lie inside the grid.
- **Metrics.** The metrics are those of `../poc-v2/route-analysis.md` §5. The dataset queries are those of the demo: 142 on S02 and 96 on S05. The stored S05 routes give the same demo-level numbers as in that report (single share 0.595, route 1 0.667, route camera recall 0.439), so the query embeddings are identical.

---

## 3. Cue quality

### 3.1 Ground resolution and error (S04, same vehicle seen by two cameras at the same time, all points)

| Coarser resolution of the two points (m per pixel) | Samples | Distance median | Distance p90 |
|---|---|---|---|
| < 0.1 | 153 | 3.2 m | 5.3 m |
| 0.1–0.2 | 51 | 14.7 m | 21.4 m |
| 0.2–0.4 | 319 | 5.8 m | 14.6 m |
| 0.4–1.0 | 330 | 11.1 m | 40.9 m |
| ≥ 1.0 | 1047 | 32.5 m | 208.6 m |

- The resolution of the box-bottom points spans three orders of magnitude (p10 0.044, median 0.465, p90 7.6 m per pixel).
- The error grows sharply beyond 0.4 m per pixel, which sets `MAX_MPP = 0.4`.
- The 0.1–0.2 bin is small (51 samples) and dominated by a few vehicles.

### 3.2 Plausibility after filtering

| | S04 | S02 | S05 |
|---|---|---|---|
| Points kept (≤ 0.4 m/px) | 45.8 % | 54.7 % | 56.6 % |
| Sightings with position cues | 311 / 405 | 489 / 566 | 468 / 634 |
| Ground speed of moving sightings, p10 / p50 / p90 | 11 / 37 / 50 km/h | 5 / 42 / 75 km/h | 6 / 30 / 53 km/h |
| Moving sightings within 3–90 km/h | 97.6 % | 93.1 % | 94.8 % |

Without the filter, 10 % of the S04 sightings had ground speeds above 180 km/h.

### 3.3 Distributions

![Cue distributions on S05](results/figures/alt7_cue_distributions.png)

*Figure 1. Cumulative distributions of the sequential and simultaneous cues on S05: same vehicle (blue) and different vehicles with Re-ID similarity ≥ 0.5 (orange). Dashed lines: veto and strong thresholds fitted on S04.*

| Median (p10–p90) | S04 same | S02 same | S05 same | S05 different, similarity ≥ 0.5 |
|---|---|---|---|---|
| Pairs: sequential / handover / simultaneous / none | 268 / 158 / 78 / 50 | 89 / 179 / 106 / 7 | 540 / 34 / 209 / 122 | 5397 / 332 / 1179 / 1439 |
| Implied speed (km/h) | 46 (27–55) | 6 (1–27) | 44 (15–54) | 106 (9–480) |
| Heading cosine | 0.996 (0.93–1.0) | −0.98 (−1.0–0.99) | 0.996 (0.93–1.0) | −0.33 (−0.99–0.99) |
| Simultaneous distance (m) | 5.5 (2.6–14.6) | 3.9 (1.7–24.2) | 15.0 (5.3–58.6) | 1006 (58–2028) |
| Handover distance (m) | 15.8 (4.2–36.4) | 17.1 (4.4–30.5) | 19.3 (7.2–35.3) | 845 (67–1928) |

- **On S04 and S05, the sequential cues behave as expected.** Same-vehicle pairs move at 44–46 km/h and head towards the other camera. Different vehicles have a wide speed range and random headings.
- **On S02, the sequential pairs are different in kind.** All four cameras watch one intersection. Same-vehicle "sequential" pairs are mostly vehicles waiting in a queue (median 6 km/h), whose short reliable segments give meaningless headings.
- **The simultaneous distance of same-vehicle pairs is larger on S05 than on S04** (p90 58.6 m against 14.6 m). Thresholds fitted on S04 therefore do not transfer one to one (§4.2).

### 3.4 Separability (AUC, cross-camera pairs with Re-ID similarity ≥ 0.5)

| Cue | S02 pairs | S02 AUC | S05 pairs | S05 AUC |
|---|---|---|---|---|
| Re-ID similarity (reference) | 931 | 0.832 | 9201 | 0.896 |
| Sequential: implied speed | 473 | 0.765 | 5915 | 0.742 |
| Sequential: heading (min of exit / entry cosine) | 449 | 0.421 | 4613 | 0.954 |
| Simultaneous: ground distance | 223 | 0.957 | 1383 | 0.969 |
| Handover: exit–entry distance | 216 | 0.862 | 366 | 0.969 |

The distance cues and, on roads between intersections, the heading cue separate same and different vehicles better than appearance does, among the pairs that appearance confuses. Implied speed is the weakest cue.

---

## 4. Clustering results

Column definitions:
- **Routes / single:** multi-camera routes / single sightings.
- **P / R / F1:** pairwise precision, recall and F1.
- **Coverage:** mean share of a vehicle's cameras in its best route.
- **Full:** share of vehicles with all their sightings in one route.
- **Single share:** share of tab 2 candidates that are single sightings.
- **Route 1:** share of queries whose first listed route is mostly the query vehicle.
- **Route cams:** cameras of the query vehicle in its first correct route ÷ its other cameras.

**S02 (validation, selection)**

| Variant | Routes / single | P | R | F1 | Coverage | Full | Single share | Route 1 | Route cams |
|---|---|---|---|---|---|---|---|---|---|
| Stored (τ 0.75, ordered prior) | 115 / 279 | 0.667 | 0.405 | 0.504 | 0.674 | 0.261 | 0.455 | 0.789 | 0.675 |
| Demo today (τ 0.70, either direction) | 139 / 197 | 0.614 | 0.519 | 0.562 | 0.755 | 0.401 | 0.335 | 0.803 | 0.732 |
| τ 0.70, veto | 132 / 262 | **0.740** | 0.382 | 0.504 | 0.684 | 0.261 | 0.418 | **0.817** | 0.735 |
| τ 0.67, veto, δ 0.12 | 142 / 207 | 0.671 | 0.491 | 0.567 | 0.749 | 0.380 | 0.352 | 0.810 | 0.768 |
| τ 0.70, δ 0.15 | 145 / 171 | 0.642 | 0.603 | 0.621 | 0.804 | 0.500 | 0.263 | 0.803 | 0.770 |
| τ 0.67 (no position) | 145 / 158 | 0.564 | 0.582 | 0.573 | 0.788 | 0.479 | 0.281 | 0.796 | 0.756 |
| **τ 0.67, δ 0.15 (selected)** | 150 / 142 | 0.616 | 0.651 | **0.633** | 0.827 | 0.563 | 0.230 | 0.796 | 0.772 |
| τ 0.65, δ 0.15 | 148 / 124 | 0.574 | **0.676** | 0.621 | **0.844** | **0.606** | **0.209** | 0.789 | **0.773** |

**S05 (demo index, test)**

| Variant | Routes / single | P | R | F1 | Coverage | Full | Single share | Route 1 | Route cams |
|---|---|---|---|---|---|---|---|---|---|
| Stored (τ 0.75, ordered prior) | 91 / 394 | **0.813** | 0.217 | 0.342 | 0.553 | 0.146 | 0.595 | 0.667 | 0.439 |
| Demo today (τ 0.70, either direction) | 124 / 251 | 0.681 | 0.398 | 0.502 | 0.674 | 0.281 | 0.371 | 0.615 | 0.490 |
| τ 0.70, veto | 133 / 290 | 0.688 | 0.239 | 0.354 | 0.593 | 0.167 | 0.481 | 0.656 | 0.424 |
| τ 0.67, veto, δ 0.12 | 159 / 197 | 0.613 | 0.296 | 0.399 | 0.657 | 0.250 | 0.304 | 0.646 | 0.460 |
| τ 0.70, δ 0.15 | 123 / 226 | 0.758 | 0.526 | 0.621 | 0.760 | 0.375 | 0.303 | 0.667 | 0.560 |
| τ 0.70, δ 0.20 | 127 / 214 | 0.767 | 0.551 | 0.641 | 0.768 | 0.396 | 0.269 | 0.667 | 0.580 |
| τ 0.67 (no position) | 136 / 166 | 0.592 | 0.493 | 0.538 | 0.751 | 0.396 | 0.284 | 0.583 | 0.498 |
| **τ 0.67, δ 0.15 (selected on S02)** | 135 / 156 | 0.686 | 0.622 | **0.652** | 0.817 | 0.510 | 0.225 | 0.667 | **0.586** |
| τ 0.65, δ 0.15 | 126 / 135 | 0.595 | **0.649** | 0.621 | **0.830** | **0.542** | **0.182** | 0.615 | 0.557 |
| Global window instead of the camera-pair prior, τ 0.70, δ 0.12 | 128 / 179 | 0.630 | 0.507 | 0.562 | 0.745 | 0.354 | 0.252 | 0.552 | 0.486 |
| Same with the camera-pair prior (either direction), τ 0.70, δ 0.12 | 124 / 228 | 0.730 | 0.495 | 0.590 | 0.746 | 0.344 | 0.306 | 0.625 | 0.530 |

![Clustering variants](results/figures/alt7_variants_pr.png)

*Figure 2. Pairwise precision and recall of all variants with the either-direction prior. Blue: with veto; orange: without; marker shape: τ; marker size: bonus δ.*

### 4.1 Findings
- **The bonus moves the curve outwards.** For each τ, increasing δ raises recall and, on S05, also precision. At τ 0.70, precision rises from 0.681 to 0.767 at δ 0.20, and recall from 0.398 to 0.551. Positive position evidence admits same-vehicle pairs that appearance alone misses: strong verdicts cover 33.6 % of the S05 same-vehicle pairs but only 1.2 % of the confusable different-vehicle pairs.
- **The selected variant keeps the precision of the demo and adds 22 points of recall** on S05. It also restores route-1 correctness to the level of the stored routes (0.667) and lifts route camera recall from 0.490 to 0.586. Its S02 F1 (0.633) is within 0.012 of the next variants, so τ 0.67–0.70 with δ 0.15–0.20 is a stable region rather than a sharp optimum.
- **The veto lowers recall far more than it raises precision.** On S05 it vetoes 16.6 % of the same-vehicle pairs, against 9.0 % on S04. Because a veto blocks every merge of two groups that contain the vetoed pair, the loss propagates. Precision does not improve on S05 (0.681 → 0.688), so the merges that cause wrong routes are not the ones the position contradicts. On S02 the veto does raise precision (0.614 → 0.740) and route 1 (0.803 → 0.817), but F1 falls back to the level of the stored routes.
- **The camera-pair time prior is still needed.** On S05, replacing it by the global window loses 0.10 in precision and 0.07 in route 1 at the same δ. The prior constrains far-apart camera pairs where the position cues are often neutral: 1439 of the 8347 confusable S05 pairs have no position evidence.

### 4.2 Why the veto thresholds do not transfer
The S04 thresholds were set to keep 95 % of the S04 same-vehicle pairs per cue, but they keep fewer on the other scenarios:

| Scenario | Same-vehicle pairs vetoed |
|---|---|
| S04 (fitted) | 9.0 % |
| S05 | 16.6 % |
| S02 | 21.8 % |

The main reasons:
- **Simultaneous distances are larger on S05** (p90 58.6 m against 14.6 m on S04). This points to calibration and box differences between cameras.
- **S02 queues break the heading cue.** In the "strong" verdict, the same tail shifts matter less, because the strong thresholds sit in the centre of the same-vehicle distribution, where it is stable across scenarios.

### 4.3 Example vehicles (S05)

| Vehicle | Demo today (τ 0.70, either direction) | Selected (τ 0.67, δ 0.15) |
|---|---|---|
| 345 (9 cameras besides the query camera) | {c016, c021, c026}, {c018, c023}, {c020, c025}; its c017 sighting merged with three unlabelled sightings | {c016, c017, c018, c021, c022, c023, c026}, {c020, c025}: 9 cameras in 2 pure routes |
| 344 | one route of 9 sightings, 2 of another vehicle (361); {c016, c020} with an unlabelled sighting; {c017, c018, c023} | the same 9-sighting route; {c016, c017, c018, c020, c023}, pure |
| 420 | {c018, c020, c021, c022, c024, c025, c026, c027}; {c023} with another vehicle (449) | one pure route over 9 cameras (c018–c027) |

---

## 5. Tab 3: re-ranking after confirmation

The user confirms the best correct listed sighting (score ≥ 0.654). The default timeline is the confirmed sighting plus, per camera, the best listed sighting that passes the check.

| Check against the confirmed sighting | S02 precision | S02 camera recall | S02 correct rejected / query | S05 precision | S05 camera recall | S05 correct rejected / query |
|---|---|---|---|---|---|---|
| Camera-pair prior, ordered (stored) | 0.943 | 0.793 | 0.03 | **0.941** | 0.615 | 0.29 |
| Camera-pair prior, either direction (demo) | 0.943 | 0.793 | 0.03 | 0.936 | 0.638 | 0.12 |
| Either direction + position veto | **0.972** | 0.761 | 0.12 | 0.939 | 0.586 | 0.38 |
| Position veto + global window | **0.972** | 0.761 | 0.12 | 0.913 | 0.605 | 0.26 |
| **Either direction, or strong position agreement** | 0.943 | 0.793 | 0.03 | 0.936 | **0.646** | **0.07** |

- **The rescue rule helps where the learned ranges are too narrow.** "Time prior or strong position" accepts correct sightings that the prior rejects only because of its narrow range, as in the vehicle 420 example (c018 → c025). It does not admit wrong ones (precision unchanged on both scenarios).
- **The S02 numbers are unchanged** because S02 uses only the global window, which already accepts these pairs.
- **The veto behaves as in the clustering:** higher precision on S02, lower recall everywhere.

---

## 6. Limitations
- **Geometry.**
  - The homography assumes a flat ground plane.
  - The box bottom is not the contact point for truncated or occluded boxes.
  - Distances are straight lines, not road distances.
  - The 0.4 m per pixel limit removes about half of the points; 25 % of the S05 sightings have no position cues.
- **S02 validates mainly the distance cues.** All four S02 cameras watch one intersection, so the selection on S02 is driven by simultaneous and handover pairs. The sequential cues are validated only through their S04 fit and the S05 test.
- **The S05 demo index covers the first 100 s of each camera.** Long transitions between distant cameras are under-represented compared with the full videos.
- **Partial labels.** GT labels cover only vehicles that cross two or more cameras. Pairs with unlabelled sightings count as different vehicles in precision.
- **Coarse grid.** The δ and τ grid is coarse (steps of 0.03 and 0.02–0.03).

---

## 7. Recommendations and next steps

| Priority | Change | Evidence | Note |
|---|---|---|---|
| 1 | **Position bonus in the route clustering:** A = S + 0.15 · strong, τ 0.67, camera-pair prior in either direction | S05: F1 0.502 → 0.652, precision kept (0.686), route 1 0.615 → 0.667, route cams 0.490 → 0.586 | Needs the ground trajectories and pair cues in the demo (about 1.5 s for the S05 demo index); thresholds from `results/alt7_cue_model.json` |
| 2 | **Tab 3: accept a sighting if the time prior passes or the positions strongly agree** | S05: camera recall 0.638 → 0.646, correct rejected 0.12 → 0.07, precision unchanged | Same cue model |
| – | Do not use the position veto (hard cannot-link) | Recall −16 points on S05 without precision gain | A soft penalty could be tested instead |
| next | **Zone-based camera links:** cluster the reliable entry and exit points per camera into zones, and learn zone-to-zone transitions with travel times on S04 | Makes direction explicit and replaces the min–max camera-pair ranges | S04 shares 18 of the 19 S05 cameras |
| next | Evaluate on the full-length S05 videos and refine `MAX_MPP` on S04 | Tests long transitions | – |

---

## 8. Reproduction

```bash
cd experiments
# sighting indexes (demo pipeline, demo environment)
(cd ../poc-v2 && ./run_safe.sh 10G ../experiments/logs/alt7_index_S04.log .venv/bin/python build_index.py --scen S04 --max-frames 3000 --out ../experiments/cache/sighting_index/S04_full)
mkdir -p cache/sighting_index/S02_full cache/sighting_index/S05_1000
ln -f ../poc-v2/index/S02_full/index.* cache/sighting_index/S02_full/
ln -f ../poc-v2/index/S05_1000/index.* cache/sighting_index/S05_1000/
# experiment (research environment)
.env312/bin/python alt7_position_cues.py fit                                  # S04 -> results/alt7_cue_model.json
.venv/bin/python alt7_position_cues.py eval --index S02_full                  # GPU only for the query embeddings
.venv/bin/python alt7_position_cues.py eval --index S05_1000 --vehicles 345 344 420
.env312/bin/python alt7_position_cues.py summary                              # selection on S02, figures
```
