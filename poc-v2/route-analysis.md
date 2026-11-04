# Route candidates: why most of them cover a single camera

Related documents: `PIPELINE.md` §5 (offline indexing, cross-camera clustering), §6.4 (route candidates), `../experiments/REPORT.md` §6 (MTMC clustering), §9.5 (recommended architecture)

Scripts: `analyze_routes.py` (all numbers below), `plot_route_analysis.py` (figures). Results: `results/route_analysis_S05_1000.json`, `results/route_analysis_S02_full.json`

---

## 1. Summary

In tab 2 of the demo, most route candidates consist of a single camera. For vehicle 345, the GT shows the vehicle in 9 indexed cameras besides the query camera, and the pipeline has one sighting of it in each of these 9 cameras. Both route candidates shown for this vehicle are nevertheless single sightings. Across all 96 dataset queries, **59.5 % of the listed route candidates are single sightings**.

The causes, in order of contribution:

1. **The cross-camera clustering links few sightings.** Only 21.7 % of the cross-camera pairs of same-vehicle sightings end up in the same route, and 394 of the 634 sightings (62 %) belong to no multi-camera route. Tab 2 lists these unlinked sightings as one-camera "routes", which produces the observation above.
2. **The appearance threshold τ = 0.75 is too strict for detected sightings.** The median Re-ID similarity of two sightings of the same vehicle in different cameras is 0.70; only 34.1 % of these pairs reach τ. 64.1 % of all same-vehicle pairs fail on appearance, alone or together with the time prior.
3. **The camera-pair time prior encodes a direction of travel.** It is learned from S04 as the minimum–maximum time difference per *ordered* camera pair, from a median of one vehicle per pair. 84 % of the camera pairs were observed in one direction only. A vehicle travelling the other way is rejected, even when its travel time is plausible. Applied to perfect S05 ground-truth tracks, the prior rejects 31 % of the true same-vehicle pairs, 79 % of them only because of the direction. Vehicle 345 drives against the S04 direction: all four of its pairs with similarity ≥ τ (0.83–0.90) are rejected for this reason.
4. **Route scores of partial routes fall below the display threshold.** A route is listed only if the query matches the mean embedding of its sightings with a score of at least 0.654. For vehicle 345, the query (taken in c019) scores 0.51–0.63 against 7 of its 9 sightings. Even after the direction fix, its partial routes score below 0.654 and are not shown.
5. **Minor:** tracker fragments (several sightings of one vehicle in one camera) affect 6.9 % of the vehicle–camera combinations, and 6.7 % of the same-vehicle pairs are eligible but refused by the average-linkage or same-camera rule.

Recommendations (§7):
- Make the time prior direction-agnostic. The change has no parameter, and on S05 it improves pairwise precision and recall at the same time.
- Re-tune τ on detected sightings of the validation scenario S02. A value of 0.70 is supported there, at a cost in route purity on S05.
- List only multi-camera routes in tab 2.
- In the longer term, improve cross-view Re-ID and replace the learned time ranges with a distance-based speed check.

---

## 2. How route candidates are produced

**Offline**, `arch_lib.cluster_tracklets` (called by `core.build_index`) clusters the 634 sightings of the S05 demo index across cameras:

1. **Seed pairs:** all pairs of sightings in different cameras with a Re-ID similarity of at least τ = 0.75 that pass the time prior, sorted by decreasing similarity.
2. **Merging:** the groups of each seed pair are merged when two conditions hold:
   - the average similarity between the two groups stays at or above τ (average linkage);
   - no camera would contain two time-overlapping members.
   The time prior is checked on the seed pair only, not on every pair of the merged groups.
3. **Result:** groups spanning at least two cameras are stored as routes (91 in the demo index). The other 394 sightings remain single.

**Time prior** (`common.learn_time_prior`, `common.time_ok` with mode `"pair"`):
- For every ordered camera pair (A, B) observed in the S04 ground truth, the range [min, max] of centre-time differences t(B) − t(A) is stored.
- A pair passes if its time difference lies within the range widened by 10 s + 25 % of the range width.
- Camera pairs not observed in S04 fall back to a global window of 148.8 s.

**Online**, tab 2 builds its list as follows:
- Candidates are the 91 routes plus the 394 single sightings.
- Each candidate is scored by the similarity between the query and the normalised mean embedding of its members.
- Candidates scoring at least 0.654 are listed.

---

## 3. Case study: vehicle 345

### 3.1 From ground truth to the route list

| Stage | Result |
|---|---|
| GT, first 100 s of each camera | 10 cameras: c026 (0–7 s) → c025 → c022, c023 → c021 → c020 → c018 → c019 (51.4–51.5 s, 2 frames) → c017 → c016 (66.5–83.1 s) |
| Our sightings | 9, one per camera; none in c019, where the vehicle is visible for only 2 frames. The dataset query is cropped in c019 (frame 515), so c019 is excluded from the search |
| Cross-camera clustering | none of the 9 sightings is linked; all 9 remain single |
| Tab 2 (score ≥ 0.654) | 2 routes: c020 (0.740) and c018 (0.664), each a single sighting |

The pipeline therefore finds the vehicle in all 9 cameras, but the clustering does not connect the sightings. The list in tab 2 consists of the single sightings that happen to score above the threshold.

### 3.2 Why no pair is linked

![Vehicle 345 pair matrix](results/figures/route_vehicle345_pairs.png)

*Figure 1. Re-ID similarity of the 36 cross-camera pairs of the 9 sightings of vehicle 345 (rows and columns in time order). Outlined cells reach τ = 0.75; × marks pairs rejected by the current time prior.*

- **Appearance:** 32 of the 36 pairs are below τ (0.48–0.74).
- **Time prior:** 28 of the 36 pairs are rejected. All 36 pairs pass when the same ranges are allowed in either direction, so every rejection is caused by the direction.
- **The only four pairs similar enough to be linked are all rejected by the time prior:**

| Pair | Similarity | Time difference | S04 range (same ordered pair) | Reading |
|---|---|---|---|---|
| c026 → c016 | 0.90 | +71.1 s | −82.5 … −71.1 s | same magnitude, opposite direction |
| c026 → c021 | 0.84 | +35.0 s | −46.5 … −37.4 s | same magnitude, opposite direction |
| c023 → c018 | 0.84 | +27.2 s | −35.0 … −30.9 s | same magnitude, opposite direction |
| c021 → c016 | 0.83 | +36.1 s | −40.4 … −33.6 s | same magnitude, opposite direction |

In S04, the vehicles observed on these camera pairs travelled from c016 towards c026. Vehicle 345 travels from c026 towards c016 with comparable travel times.

### 3.3 What the fixes change for this vehicle

| Configuration | Routes containing vehicle 345 | Tab 2 for the vehicle 345 query |
|---|---|---|
| Current | none (9 single sightings) | c020 (0.740), c018 (0.664) |
| Prior in either direction, τ 0.75 | {c026, c021, c016}, {c023, c018}; both pure | c020 (0.740) |
| Prior in either direction, τ 0.70 | {c026, c021, c016}, {c023, c018}, {c025, c020}, all pure; in addition, its c017 sighting is merged with three unlabelled sightings of other vehicles | c025 → c020 (0.739, 2/2) |

- The direction fix creates two correct multi-camera routes. However, they are not listed, because the query matches their members poorly:

  | Sighting | c026 | c025 | c022 | c023 | c021 | c020 | c018 | c017 | c016 |
  |---|---|---|---|---|---|---|---|---|---|
  | Query score | 0.57 | 0.63 | 0.53 | 0.58 | 0.57 | 0.74 | 0.66 | 0.53 | 0.51 |

  The query crop from c019 shows a view that differs from most other cameras.
- A perfect route (all 9 sightings) would score 0.713 and would be listed. Only partial routes fall below the threshold.

---

## 4. All vehicles of the demo index

### 4.1 Where same-vehicle pairs are lost

There are 905 cross-camera pairs of sightings that belong to the same labelled vehicle (S05 demo index; GT is used for evaluation only).

| Outcome | Pairs | Share |
|---|---|---|
| Linked (same route) | 196 | 21.7 % |
| Similarity < τ, time prior passes | 362 | 40.0 % |
| Similarity < τ and rejected by the time prior | 218 | 24.1 % |
| Similarity ≥ τ, rejected by the time prior only because of the direction | 56 | 6.2 % |
| Similarity ≥ τ, rejected by the time prior (range too narrow) | 12 | 1.3 % |
| Similarity ≥ τ and time passes, but the merge is refused (average linkage, same-camera overlap) | 61 | 6.7 % |

Appearance is the largest single factor (64.1 % of the pairs fail on similarity). The time prior is the second (31.6 %).

### 4.2 Appearance

| Similarity percentiles (10 / 25 / 50 / 75 / 90) | S05 | S02 |
|---|---|---|
| Same vehicle, different cameras | 0.55 / 0.61 / 0.70 / 0.77 / 0.83 | 0.48 / 0.59 / 0.74 / 0.83 / 0.89 |
| Different vehicles, different cameras | 0.18 / 0.25 / 0.33 / 0.41 / 0.50 | 0.08 / 0.13 / 0.21 / 0.30 / 0.40 |
| Same-vehicle pairs ≥ τ 0.75 | 34.1 % | 47.3 % |
| Different-vehicle pairs ≥ τ 0.75 | 0.09 % | 0.24 % |

- **τ is far from the bulk of different-vehicle pairs.** Fewer than 1 in 400 different-vehicle pairs reaches 0.75, while two thirds of the same-vehicle pairs do not.
- **The errors that remain come from hard negatives.** These are vehicles of the same model and colour, which the percentiles do not show. At τ 0.75, 18.7 % of the linked pairs are already wrong (pairwise precision 0.813, §5).
- **The underlying limit is cross-view similarity.** Front, side and rear views of one vehicle are embedded far apart (`../experiments/REPORT.md` §5).

### 4.3 The time prior

| | S05 (prior learned from S04) | S02 (prior learned from S01) |
|---|---|---|
| Camera pairs observed in the training GT | 286 | 10 |
| Observed in one direction only | 240 (84 %) | 0 |
| Vehicles per camera pair, median (max) | 1 (22) | 73 (81) |
| Same-vehicle camera pairs in the indexed GT (perfect tracks) | 926 | 499 |
| … with a training range for that camera pair | 911 | 0 (no shared cameras: global window only) |
| … rejected by the current prior | 286 (31 %) | 42 (8 %) |
| … rejected only because of the direction | 226 (79 % of the rejections) | 0 |

- **Two defects follow from the estimator.** A minimum–maximum range from a median of one vehicle per pair is both too narrow and one-directional. The direction defect accounts for 79 % of the rejections of true pairs. The remaining 21 % are vehicles that are faster or slower than the few training vehicles. For example, vehicle 420 needs 54.5 s from c018 to c025, against an S04 range of 39–43 s.
- **S02 is not affected and cannot validate the fix.** S01 and S02 share no cameras, so S02 uses only the global window.
- **The same prior drives the re-ranking after confirmation in tab 3.** The defect therefore also moves correct sightings to the end of that list.

### 4.4 Fragments

- **Fragments are rare.** In S05, 28 of the 406 vehicle–camera combinations (6.9 %) have two or more sightings (S02: 18 of 395).
- **A simple stitching rule was tested.** It joins same-camera sightings that continue each other: time gap within ±1.5 s, end box within 1.5 box heights of the start box, similarity ≥ 0.5. The rule formed 53 groups:
  - 10 groups contain one labelled vehicle;
  - 6 groups join two labelled vehicles (wrong);
  - 37 groups include unlabelled vehicles and cannot be judged. CityFlow labels only vehicles that cross two or more cameras.
- **Stitching hurts accuracy.** It lowered pairwise precision from 0.813 to 0.729 without a meaningful recall gain (§5), so it is not recommended in this form.

### 4.5 What the user sees in tab 2

| | S05 | S02 |
|---|---|---|
| Dataset queries | 96 | 142 |
| Route candidates listed per query (mean) | 1.9 | 1.8 |
| Share of listed candidates that are single sightings | 59.5 % | 45.5 % |
| Perfect route of the query vehicle would be listed (score ≥ 0.654) | 83.8 % of 80 queries | 98.2 % of 114 queries |

Most listed candidates are single sightings because most sightings are single. When clustering does connect a vehicle's sightings completely, the route is usually listed: 83.8 % of perfect routes reach the threshold on S05.

---

## 5. Counterfactual experiments

`analyze_routes.py` re-implements the clustering with switchable parts. With the current settings it reproduces the 91 stored S05 routes and the 115 stored S02 routes exactly. Each variant changes one part and is evaluated with the GT of the same index.

**Metrics**

| Metric | Definition |
|---|---|
| Pair precision | Among cross-camera sighting pairs placed in one route, the share that belong to the same labelled vehicle |
| Pair recall | Among cross-camera pairs of sightings of the same labelled vehicle, the share placed in one route |
| Coverage | Per vehicle with sightings in ≥ 2 cameras: cameras in its best route ÷ cameras with its sightings (mean) |
| Fully linked | Share of those vehicles whose sightings are all in one route |
| Single share | Share of the tab 2 candidates (score ≥ 0.654, query camera excluded) that are single sightings |
| Route 1 | Share of queries whose first listed route is mostly (> 50 %) the query vehicle |
| Route cams | Cameras of the query vehicle in its first mostly-correct listed route ÷ its other indexed cameras |

**S05 (demo index; diagnostic only, test scenario)**

| Variant | Pair P | Pair R | Pair F1 | Coverage | Fully linked | Single share | Route 1 | Route cams |
|---|---|---|---|---|---|---|---|---|
| **Current** (ordered-pair prior, τ 0.75) | 0.813 | 0.217 | 0.342 | 0.553 | 0.146 | 0.595 | 0.667 | 0.439 |
| Prior in either direction, τ 0.75 | **0.835** | 0.262 | 0.399 | 0.575 | 0.156 | 0.547 | 0.667 | 0.448 |
| No time prior, τ 0.75 | 0.728 | 0.269 | 0.392 | 0.576 | 0.146 | 0.509 | 0.625 | 0.421 |
| Fragment stitching, τ 0.75 | 0.729 | 0.225 | 0.344 | 0.550 | 0.146 | 0.628 | 0.656 | 0.432 |
| Either direction, τ 0.72 | 0.737 | 0.359 | 0.483 | 0.658 | 0.260 | 0.409 | 0.615 | 0.468 |
| Either direction, τ 0.70 | 0.681 | 0.398 | 0.502 | 0.674 | 0.281 | 0.371 | 0.615 | 0.490 |
| Either direction, τ 0.68 | 0.634 | 0.456 | 0.531 | 0.734 | 0.365 | 0.314 | 0.583 | 0.481 |
| Either direction, τ 0.65 | 0.503 | 0.556 | 0.528 | 0.793 | 0.458 | 0.225 | 0.573 | 0.521 |
| Either direction, τ 0.60 | 0.344 | 0.656 | 0.451 | 0.822 | 0.490 | 0.167 | 0.490 | 0.457 |

**S02 (full-length index, 566 sightings; validation scenario)**

The time-prior variants coincide on S02 (§4.3), so only τ is varied. The S02 index was built with the same settings as the demo index (`build_index.py --scen S02 --max-frames 3000`).

| τ | Pair P | Pair R | Pair F1 | Coverage | Fully linked | Single share | Route 1 | Route cams |
|---|---|---|---|---|---|---|---|---|
| **0.75** (current) | 0.667 | 0.405 | 0.504 | 0.674 | 0.261 | 0.455 | 0.789 | 0.675 |
| 0.72 | 0.645 | 0.496 | 0.561 | 0.735 | 0.366 | 0.373 | **0.803** | 0.729 |
| 0.70 | 0.614 | 0.519 | 0.562 | 0.755 | 0.401 | 0.335 | **0.803** | 0.732 |
| 0.68 | 0.584 | 0.557 | 0.570 | 0.777 | 0.451 | 0.292 | 0.789 | 0.744 |
| 0.65 | 0.542 | 0.603 | **0.571** | 0.802 | 0.514 | 0.256 | 0.782 | **0.748** |
| 0.60 | 0.448 | 0.638 | 0.527 | 0.830 | 0.563 | 0.188 | 0.683 | 0.678 |
| 0.75, no time prior | 0.465 | 0.420 | 0.441 | 0.682 | 0.268 | 0.415 | 0.768 | 0.636 |

![Precision-recall trade-off of tau](results/figures/route_tau_tradeoff.png)

*Figure 2. Pairwise precision and recall for τ from 0.75 to 0.60. Solid lines: time prior in either direction (on S02 identical to the current prior). Dashed line: current prior on S05 (τ 0.75, 0.70, 0.65). Grey curves: equal F1.*

**Findings**
- **The direction fix improves every S05 metric, precision included** (0.813 → 0.835), and leaves route 1 unchanged. It removes rejections of true pairs only.
- **Removing the time prior entirely lowers precision** (S05 0.813 → 0.728, S02 0.667 → 0.465). The prior is useful once the direction defect is removed.
- **Lowering τ trades purity for coverage on both scenarios.**
  - On S02, pair F1 is flat between τ 0.72 and 0.65 (0.561–0.571) and clearly above 0.75 (0.504).
  - On S02, route 1 is best at 0.72–0.70 (0.803).
  - On S05, route 1 drops from 0.667 to 0.615 at τ 0.70, while coverage rises from 0.575 to 0.674 and the single share falls from 0.547 to 0.371.
- **Fragment stitching, as tested, does not help.**

---

## 6. Conclusions

1. Tab 2 shows mostly one-camera candidates because the clustering leaves 62 % of the sightings unlinked, and every unlinked sighting that matches the query is listed as a "route".
2. The dominant limit is cross-view appearance. Two sightings of one vehicle in different cameras have a median similarity of 0.70, below τ = 0.75.
3. The time prior has a structural defect: it is directional and too narrow because it is a minimum–maximum range over very few training vehicles. It rejects 31 % of the true same-vehicle camera pairs even with perfect tracks. Vehicle 345 is a direct example: its four high-similarity pairs are rejected only because it drives in the direction not seen in S04.
4. Route scoring adds a further loss for queries whose view differs from most cameras. Partial routes of such a vehicle score below the threshold even when they are correct (vehicle 345).

---

## 7. Recommendations

| Priority | Change | Evidence | Cost / risk |
|---|---|---|---|
| 1 | **Direction-agnostic time prior** (`--time-prior either`): accept a pair if its time difference fits the training range of the camera pair in either direction | S05: precision 0.813 → 0.835, recall 0.217 → 0.262, single share 0.595 → 0.547, route 1 unchanged; vehicle 345 gets two correct multi-camera routes. No parameter. Also improves the re-ranking in tab 3 | Cannot be validated on S02 (no shared cameras with S01); justified by the estimator defect in §4.3 |
| 2 | **Show only multi-camera routes in tab 2** (single sightings already appear in tab 1), or mark them as "single sighting" | Removes the one-camera entries that make up 59.5 % of the current list | Presentation only; no accuracy change |
| 3 | **Re-tune τ on detected sightings of S02** (`--tau`): 0.70 (best route 1 on S02 together with 0.72; F1 0.562 vs 0.504) | With priority 1, S05 coverage 0.575 → 0.674, route cams 0.448 → 0.490, single share 0.547 → 0.371 | S05 route 1 0.667 → 0.615 and pair precision 0.835 → 0.681: routes become longer but less pure. Requires a decision on that trade-off |
| 4 | **Distance-based travel-time check** instead of learned ranges: the time difference must correspond to a plausible speed over the distance between the cameras (GPS from `calibration.txt`, already used for the map) | Addresses both prior defects and works for camera pairs without training data | Needs a speed range and a road-distance approximation; to be evaluated on S02 and S04 |
| 5 | **Cross-view Re-ID:** viewpoint-aware training or multi-view aggregation | Addresses the dominant cause (§4.1, §4.2) | Model work (`../experiments/REPORT.md` §7.2) |
| – | Not recommended: fragment stitching with the simple continuity rule | Precision 0.813 → 0.729 | – |

**Status.** Priorities 1 and 3 are available as server options: `app.py --tau 0.70 --time-prior either` re-clusters the stored embeddings at start (no re-indexing), and `evaluate_index.py` accepts the same options. With these options on the S05 demo index:

| Metric | Stored routes (τ 0.75, ordered prior) | τ 0.70, either direction |
|---|---|---|
| Multi-camera routes / single sightings | 91 / 394 | 124 / 251 |
| Route candidates, R1 (top-10 protocol of `evaluate_index.py`) | 0.729 | 0.677 |
| Route candidates, camera recall@10 | 0.885 | 0.920 |
| Tab 3 default timeline: precision / camera recall (73 queries, best correct listed sighting confirmed) | 0.941 / 0.615 | 0.936 / 0.638 |
| Tab 3: correct sightings marked "inconsistent" per query | 0.29 | 0.12 |

Route scoring (cause 4) is not addressed by the measurements above. Possible changes are to list a route when its best member reaches the threshold, or to score routes by their best members instead of the mean. These need their own evaluation before adoption.

---

## 8. Reproduction and limitations

```bash
cd poc-v2
./run_safe.sh 10G logs/index_S02_full.log .venv/bin/python build_index.py --scen S02 --max-frames 3000 --out index/S02_full
.venv/bin/python analyze_routes.py --index index/S05_1000 --vehicle 345      # -> results/route_analysis_S05_1000.json
.venv/bin/python analyze_routes.py --index index/S02_full                   # -> results/route_analysis_S02_full.json
.venv/bin/python plot_route_analysis.py                                      # -> results/figures/route_*.png
```

- **S05 is the test scenario.** It is used here to diagnose the behaviour of the demo, not to choose parameters. τ is chosen on S02, and the direction fix has no parameter.
- **GT is used for evaluation only.** Our sightings carry the GT vehicle id of the matched GT track (IoU 0.3, as in `PIPELINE.md` §5.2). Sightings without a match count as different vehicles. Because CityFlow labels only vehicles that cross two or more cameras, a few of them may belong to labelled vehicles whose GT matching failed.
- **Demo-level numbers depend on the query protocol.** They use the demo's dataset queries: one crop per vehicle from the camera where its GT box is largest, query camera excluded, threshold 0.654.
