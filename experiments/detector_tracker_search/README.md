# Detector and tracker chosen by search accuracy

The search index stores one embedding per sighting, and a sighting is a tracklet produced by a detector and a tracker. The earlier comparison in `experiments/detector_comparison` ranks detectors and trackers by single-camera IDF1 on frame subsets, a score that ignores every prediction without an overlapping GT box and never measures search. This experiment chooses the detector and the tracker by what the system is for: the search accuracy of the index that each combination produces on S02.

| Question | Section |
|---|---|
| Which detector × tracker combination gives the most accurate photo search? Which one does the fixed selection rule choose? | 3 |
| How do the indexes differ (coverage, fragmentation, merged sightings, distractors), and does this explain the accuracy? | 4 |
| What does the extra NMS before tracking change? | 5 |
| Do the conclusions hold for cross-camera linking? | 6 |
| Does the ranking depend on the crop setting? | 7 |
| How far is each index from a gallery of GT tracklets? | 8 |
| What does each combination cost to build? | 9 |

---

## 1. Summary

All results are on S02 (4 cameras, 145 vehicles, 450 photo-search queries). mAP is on a 0–1 scale, so 0.02 is two percentage points. Differences are paired differences on the same queries, with 95 % intervals from a bootstrap over vehicles; * marks a difference whose interval excludes zero (Section 2.5).

**The selection rule chose YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40 before tracking.** The baseline (YOLO26x + ByteTrack without extra NMS) is significantly below the best combination (−0.020, interval −0.032 to −0.009), so step 3 of the rule applied: four combinations are not significantly below the best, two of them with YOLO26x, and of these two BoT-SORT has the higher mAP (0.912 against 0.911 for TrackTrack).

| Combination | Photo-search mAP | 95 % interval | − baseline | 95 % interval | Rank-1 | Recall@5 | Queries without a correct sighting | GT tracklets covered | Sightings per covered GT tracklet | Merged sightings | Unlabelled sightings | Build time (s) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO26x + BoT-SORT (rule's choice)** | **0.912** | 0.889–0.932 | +0.020* | +0.009 to +0.032 | 0.898 | 0.989 | 3 | 394 | 1.02 | 0 | 143 | 242 |
| YOLO26x + TrackTrack | 0.911 | 0.890–0.931 | +0.019* | +0.005 to +0.033 | 0.896 | 0.987 | 4 | 385 | 1.02 | 0 | 73 | 214 |
| RT-DETRv2-R50 + TrackTrack | 0.910 | 0.889–0.929 | +0.018* | +0.005 to +0.031 | 0.896 | 0.984 | 5 | 388 | 1.03 | 0 | 108 | 333 |
| RT-DETRv2-R50 + BoT-SORT | 0.909 | 0.886–0.929 | +0.017* | +0.005 to +0.029 | 0.893 | 0.989 | 4 | 391 | 1.02 | 0 | 317 | 371 |
| YOLO26x + FastTrack | 0.897 | 0.875–0.919 | +0.005 | −0.001 to +0.012 | 0.876 | 0.984 | 4 | 388 | 1.01 | 1 | 162 | 232 |
| RT-DETRv2-R50 + ByteTrack | 0.895 | 0.869–0.916 | +0.003 | −0.012 to +0.016 | 0.878 | 0.982 | 6 | 382 | 1.01 | 0 | 325 | 363 |
| YOLO26x + ByteTrack | 0.895 | 0.872–0.916 | +0.003 | −0.003 to +0.009 | 0.876 | 0.984 | 4 | 389 | 1.01 | 1 | 150 | 231 |
| RT-DETRv2-R50 + FastTrack | 0.893 | 0.867–0.916 | +0.001 | −0.014 to +0.015 | 0.878 | 0.982 | 6 | 379 | 1.02 | 0 | 368 | 393 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.892 | 0.869–0.913 | — | — | 0.873 | 0.984 | 4 | 390 | 1.06 | 1 | 153 | 249 |

All rows except the baseline apply class-agnostic NMS at IoU 0.40 before tracking. Queries without a correct sighting are out of 450 and score AP = 0. GT tracklets covered are out of 450. Build time is the wall time of all stages, including detection (113 s for YOLO26x and 217 s for RT-DETRv2-R50), which is computed once per detector and shared by its combinations (Section 9). The definitions of the index metrics are in Section 2.7.

| Question | Result |
|---|---|
| Detector or tracker (Section 3) | The tracker decides, the detector does not. With NMS, BoT-SORT and TrackTrack are 0.017 to 0.020 above the baseline with either detector (all significant), ByteTrack and FastTrack 0.001 to 0.005 (none significant). With the same tracker, YOLO26x and RT-DETRv2-R50 differ by 0.004 or less. |
| What separates the trackers (Section 4) | Not coverage, fragmentation, merged sightings or the number of distractors, which are similar or do not follow the accuracy. Crops are cut from the tracker's Kalman-filtered box. ByteTrack and FastTrack filter the aspect ratio of the box strongly, and 9.7 to 12.1 % of their boxes overlap the best detection of the frame with IoU below 0.8, against 0.0 to 1.7 % for BoT-SORT and TrackTrack. This diagnostic was added after the first evaluation. |
| Extra NMS (Section 5) | No effect with YOLO26x (−0.003 to 0.000, not significant). Needed with RT-DETRv2-R50: without it, ByteTrack, BoT-SORT and FastTrack produce 1.3 to 1.8 times as many sightings, many of them parallel tracks of the same vehicle, and lose 0.070 to 0.104 mAP; TrackTrack loses 0.010. |
| Linking (Section 6) | The same four combinations lead (mAP 0.902 to 0.919, baseline 0.877). Not used for the choice. |
| Crop setting (Section 7) | The four BoT-SORT and TrackTrack combinations rank first under all three crop settings. With 5 evenly spaced crops, the rule would choose YOLO26x + TrackTrack. The 10 largest crops beat 5 evenly spaced crops for every combination, by 0.017 to 0.029 (all significant). |
| GT reference (Section 8) | A gallery of GT tracklets reaches 0.945. The best index is 0.034 below it, the baseline 0.053. |
| Cost (Section 9) | Detection: YOLO26x 72 frames/s, RT-DETRv2-R50 37 frames/s (partly measured under memory pressure from another process). Builds take 214 to 393 s; the rule's choice takes 242 s, the baseline 249 s. |

**Conclusions**
- **Rule's choice: YOLO26x + BoT-SORT, NMS at IoU 0.40.** It is the combination to evaluate on S05.
- **The gain over the baseline comes from the tracker, not from the NMS.** YOLO26x + BoT-SORT without NMS is within 0.001 of the same combination with NMS and 0.018 above the baseline (significant). With YOLO26x the NMS is harmless and can be kept for consistency with RT-DETRv2-R50, which needs it.
- **YOLO26x + TrackTrack is equivalent on S02** (−0.001, interval −0.012 to +0.010). It produces fewer sightings (466 against 544) and half as many unlabelled ones (73 against 143), at a slightly lower coverage (385 against 394 GT tracklets). S02 cannot separate the two.
- **RT-DETRv2-R50 brings no accuracy** over YOLO26x with any tracker and costs about twice the detection time.
- **Observation:** the diagnostics point to the box from which the crops are cut, not to the association. If so, cutting crops from the matched detection instead of the Kalman-filtered box could give the same gain with any tracker. This was not tested.

---

## 2. Setup

### 2.1 Hardware and software
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 47 GB available to WSL2 (Linux 6.18) |
| Environment | uv project in this directory, depending on `vehicle_search` (editable): Python 3.12, torch 2.10.0 + CUDA 12.8, transformers 5.22.1, ultralytics 8.4.199, with the NumPy and OpenCV versions of `vehicle_search/uv.lock` |
| Index builds | `vehicle_search.build_index.build()`, one build per combination, all on the same machine; the GPU ran one job at a time |

### 2.2 Data
- **S02 only:** all 4 cameras (c006 to c009), every frame (8,109 frames), 145 GT vehicles, 450 GT tracklets (the GT boxes of one vehicle in one camera). The GT annotates only vehicles seen by two or more cameras, so every GT tracklet has a GT tracklet of the same vehicle in another camera.
- **S05 is not used** in any form: it is reserved for the final evaluation of the chosen combination.

### 2.3 Candidates
| Detector | Extra NMS before tracking | Trackers |
|---|---|---|
| YOLO26x (COCO, input 640, score > 0.1, car / bus / truck) | class-agnostic, IoU 0.40 | ByteTrack, BoT-SORT, FastTrack, TrackTrack |
| RT-DETRv2-R50 (COCO, `PekingU/rtdetr_v2_r50vd`, score > 0.1, car / bus / truck, one label per query) | class-agnostic, IoU 0.40 | ByteTrack, BoT-SORT, FastTrack, TrackTrack |

- **Primary set (9 combinations):** the 8 combinations of the table, plus the **baseline**, YOLO26x + ByteTrack without extra NMS, which is the combination named in the proposal and the default configuration of `vehicle_search`.
- **Secondary set (7 combinations, never used for the choice):** the other combinations without extra NMS, to show the effect of the NMS.
- **NMS:** IoU 0.40 is the value selected on S02 in `experiments/detector_comparison`. Without it, RT-DETRv2 returns about 104 vehicle boxes per frame at this score threshold, many of them overlapping (`vehicle_search/README.md`, Section 6.3).
- **Trackers:** four of the trackers built into ultralytics 8.4.199 (the four that `vehicle_search` supports), each with its ultralytics default parameters. They replay the cached detections of their detector (`img=None`): no global motion compensation (the cameras are static), no appearance features, and no recovery of NMS-suppressed boxes in TrackTrack, which needs the raw detector outputs.

### 2.4 Settings fixed for every combination
| Stage | Setting |
|---|---|
| Tracklet filter | `vehicle_search` defaults: at least 10 frames, at least 50 % of the bottom-centre points inside the ROI, not static |
| Candidate crops | up to 30 evenly spaced frames per tracklet, 5 % margin, longest side at most 512 px |
| Embedder | SigLIP2-B/16 at 384 × 384, fine-tuned on S01, S03 and S04 with `experiments/matching_postprocessing/train.py`, checkpoint selected on S02 (SHA-256 `484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8`); fp16, batch 64 |
| Selection and aggregation | the 10 largest of the candidate crops, area-weighted mean (`experiments/crop_selection`) |
| Matching | cosine similarity |

On GT tracklets, `experiments/matching_postprocessing` reports for this checkpoint an S02 mAP of 0.943 and Rank-1 of 0.933, and an S05 mAP of 0.716 and Rank-1 of 0.813 (cosine similarity). Section 8 compares the protocol of that evaluation with the one used here and reproduces its S02 values.

### 2.5 Evaluation protocols
| Protocol | Query | Gallery | Use |
|---|---|---|---|
| **Photo search** (primary) | One crop per GT tracklet (450): the crop of its largest GT box over all frames, cut with the crop settings of the index (5 % margin, longest side 512 px, JPEG quality 92) by the crop code of `vehicle_search`, embedded with the same embedder. The queries are fixed once and identical for every combination. | All sightings of the index in the other cameras, including sightings without a GT label, which act as distractors | Choice of the combination |
| **Linking** (secondary) | Each sighting with a GT label, represented by its index embedding | All sightings of the index in the other cameras | Reported, not used for the choice |

- **Correct sighting:** a sighting whose GT label (`gt_labels.json` of the index, the rule of `vehicle_search/README.md`, Section 2.7) is the query's vehicle.
- **Queries without a correct sighting:** in photo search, a query whose vehicle has no correct sighting in the gallery scores AP = 0, Rank-1 = 0 and Recall@5 = 0. It is never dropped, because dropping it would reward a combination that misses vehicles. Every result gives the number of such queries out of 450. In linking, as in `experiments/crop_selection`, a query without a correct sighting in another camera is left out, so the query set differs between combinations.
- **Metrics:** mAP (primary), Rank-1 (a correct sighting ranked first) and Recall@5 (a correct sighting among the first five).
- **Uncertainty:** 95 % intervals from 1,000 bootstrap resamples of the 145 vehicles; a resample keeps all queries of each drawn vehicle. All combinations are evaluated on the same resamples, so differences between two combinations are paired (each minus the baseline and each minus the best). A difference is called significant when its interval excludes zero (marked * in the tables).

### 2.6 Selection rule
The rule was written into `evaluate.py` and into this section before any search result was computed, and it is recorded in `results/eval.json`:

1. Among the 9 primary combinations, take those whose photo-search mAP is not significantly below the best one (the upper end of the 95 % interval of the paired difference to the best is not negative).
2. If the baseline is among them, choose the baseline.
3. Otherwise prefer YOLO26x over RT-DETRv2-R50, then the tracker with the highest photo-search mAP.

The rule favours the baseline because it is the configuration already in use; a change has to be supported by a significant difference. After the first evaluation, the code of the rule was moved into a function so that it could also be applied to the crop settings of Section 7; its output on the index setting is unchanged (checked against the first run).

### 2.7 Index metrics
These metrics explain differences in accuracy; they are not used for the choice.

| Metric | Definition |
|---|---|
| Sightings | Tracklets in the index (after the tracklet filter, with at least one valid candidate crop) |
| Labelled / unlabelled | Sightings with and without a GT label. Unlabelled sightings are false detections, fragments too short to take a label, merged tracks, or real vehicles that the GT does not annotate because they appear in one camera only. |
| GT tracklets covered | GT tracklets (camera, vehicle) that at least one sighting of that camera carries as its label, out of 450 |
| Fragmentation | Labelled sightings per covered GT tracklet |
| Merged sightings | A sighting is **merged** if at least two different GT vehicles are each matched to it on at least max(10, 10 % of its frames) frames. Matches are the per-frame one-to-one assignments between the camera's tracklet boxes and its GT boxes (Hungarian algorithm on IoU, IoU ≥ 0.3), i.e. the same matches from which the GT labels are voted. Ten frames is the minimum length of a tracklet, so each of the two parts would be a tracklet on its own. Merges with vehicles that the GT does not annotate are not counted. |
| Raw tracks | Tracks returned by the tracker before the tracklet filter |
| Build time | Wall time per stage of the build, model loading included. Detection runs once per detector and is shared by its 8 combinations. |

Diagnostics added after the first evaluation, to explain the results of Sections 3 and 5 (they change no result and not the rule):

| Diagnostic | Definition |
|---|---|
| Box alignment | For every box of every sighting (the tracker's Kalman-filtered box, from which the crops are cut): the IoU with the best-overlapping detection of the same frame among the detections the tracker received (after the NMS, if any), and, where that IoU is at least 0.5, the absolute difference of the two boxes' log aspect ratios, \|log(w/h) − log(w′/h′)\|. Also the IoU of each labelled sighting with the GT box of its vehicle on the frames where the two are matched. |
| Duplicates | Unlabelled sightings that repeat a labelled sighting of the same camera: box IoU ≥ 0.5 with one labelled sighting on at least half of the unlabelled sighting's frames |
| Uncovered GT tracklets | Length (number of GT boxes) and camera of the GT tracklets that no sighting covers |

---

## 3. Photo search

![Figure 1](results/figures/fig1_photo_search.png)

*Figure 1. Photo-search mAP of all 16 combinations with 95 % bootstrap intervals (left) and the paired difference to the baseline (right). Filled markers: NMS at IoU 0.40 before tracking (the 8 primary combinations); hollow markers: no extra NMS (the baseline and the 7 secondary combinations, Section 5).*

| Combination | mAP | − best | 95 % interval | Rank-1 | 95 % interval | Recall@5 | mAP of the queries with a correct sighting |
|---|---:|---:|---|---:|---|---:|---:|
| YOLO26x + BoT-SORT | 0.912 | — | — | 0.898 | 0.863–0.930 | 0.989 | 0.918 |
| YOLO26x + TrackTrack | 0.911 | −0.001 | −0.012 to +0.010 | 0.896 | 0.862–0.925 | 0.987 | 0.919 |
| RT-DETRv2-R50 + TrackTrack | 0.910 | −0.002 | −0.013 to +0.007 | 0.896 | 0.862–0.928 | 0.984 | 0.920 |
| RT-DETRv2-R50 + BoT-SORT | 0.909 | −0.003 | −0.012 to +0.005 | 0.893 | 0.858–0.925 | 0.989 | 0.917 |
| YOLO26x + FastTrack | 0.897 | −0.014* | −0.026 to −0.003 | 0.876 | 0.836–0.909 | 0.984 | 0.906 |
| RT-DETRv2-R50 + ByteTrack | 0.895 | −0.017* | −0.033 to −0.004 | 0.878 | 0.839–0.914 | 0.982 | 0.907 |
| YOLO26x + ByteTrack | 0.895 | −0.017* | −0.029 to −0.005 | 0.876 | 0.839–0.910 | 0.984 | 0.903 |
| RT-DETRv2-R50 + FastTrack | 0.893 | −0.019* | −0.035 to −0.005 | 0.878 | 0.840–0.911 | 0.982 | 0.905 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.892 | −0.020* | −0.032 to −0.009 | 0.873 | 0.837–0.904 | 0.984 | 0.900 |

The 9 primary combinations, ordered by mAP; all but the baseline with NMS at IoU 0.40. "− best" is the paired mAP difference to YOLO26x + BoT-SORT. The last column is the mAP over the 444 to 447 queries that have a correct sighting in the gallery; it is a diagnostic and not used for the choice.

### 3.1 What the selection rule chose
1. The best combination is YOLO26x + BoT-SORT (0.912). Three others are not significantly below it: YOLO26x + TrackTrack, RT-DETRv2-R50 + TrackTrack and RT-DETRv2-R50 + BoT-SORT. The other five, including the baseline, are significantly below it (−0.014 to −0.020).
2. The baseline is not among the four.
3. Two of the four use YOLO26x; of these, BoT-SORT has the higher mAP (0.912 against 0.911). **The rule chose YOLO26x + BoT-SORT with NMS at IoU 0.40.**

### 3.2 Observations
- **Two groups, separated by the tracker.** The BoT-SORT and TrackTrack combinations reach 0.909 to 0.912, the ByteTrack and FastTrack combinations 0.892 to 0.897. The group a combination falls in does not depend on the detector: with the same tracker, YOLO26x and RT-DETRv2-R50 differ by 0.004 or less.
- **The difference is in the ranking, not in missing vehicles.** Every combination leaves only 3 to 6 of the 450 queries without a correct sighting, and the mAP over the queries that have one shows the same two groups (0.917 to 0.920 against 0.900 to 0.907).
- **The gain is spread over many queries.** Against the baseline, the rule's choice has a higher AP on 78 queries, a lower AP on 35 and the same AP on 337 (`results/per_query_ap.json`).
- **Recall@5 is close to saturation** (0.982 to 0.989 for all nine): almost every vehicle has a correct sighting among the first five results. The differences between combinations lie in the order of the correct sightings and in Rank-1 (0.873 to 0.898).
- **The rule chose between two equivalent combinations.** YOLO26x + BoT-SORT and YOLO26x + TrackTrack differ by 0.001 with an interval of −0.012 to +0.010. The rule's preference for the higher point estimate decides the tie; S02 does not.

---

## 4. Index metrics

![Figure 2](results/figures/fig2_index_metrics.png)

*Figure 2. Index metrics of all 16 combinations (Section 2.7). Filled markers: NMS at IoU 0.40; hollow markers: no extra NMS.*

| Combination | Raw tracks | Sightings | Labelled | Unlabelled (share) | GT tracklets covered | Sightings per covered GT tracklet | Merged | Frames per sighting (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26x + ByteTrack | 1,010 | 543 | 393 | 150 (28 %) | 389 | 1.01 | 1 | 70 |
| YOLO26x + BoT-SORT | 958 | 544 | 401 | 143 (26 %) | 394 | 1.02 | 0 | 69.5 |
| YOLO26x + FastTrack | 993 | 554 | 392 | 162 (29 %) | 388 | 1.01 | 1 | 72.5 |
| YOLO26x + TrackTrack | 595 | 466 | 393 | 73 (16 %) | 385 | 1.02 | 0 | 56 |
| RT-DETRv2-R50 + ByteTrack | 1,711 | 712 | 387 | 325 (46 %) | 382 | 1.01 | 0 | 74 |
| RT-DETRv2-R50 + BoT-SORT | 1,621 | 714 | 397 | 317 (44 %) | 391 | 1.02 | 0 | 70 |
| RT-DETRv2-R50 + FastTrack | 1,639 | 753 | 385 | 368 (49 %) | 379 | 1.02 | 0 | 72 |
| RT-DETRv2-R50 + TrackTrack | 633 | 506 | 398 | 108 (21 %) | 388 | 1.03 | 0 | 67 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 1,225 | 567 | 414 | 153 (27 %) | 390 | 1.06 | 1 | 66 |

Every tracklet of every index has at least one valid candidate crop, so sightings = tracklets after the filter. The GT labels of all sightings were recomputed from the matches and agree with `gt_labels.json` in every index.

- **Coverage is similar and limited by short GT tracklets.** The nine indexes cover 379 to 394 of the 450 GT tracklets. The 56 to 71 uncovered GT tracklets have a median length of 5 to 8 frames, against 30 for the covered ones; 35 to 42 of them are shorter than the 10-frame minimum of the tracklet filter (61 of the 450 GT tracklets are), and 31 to 35 are in camera c008. Coverage does not follow the accuracy: YOLO26x + TrackTrack, second in mAP, covers fewer GT tracklets (385) than five of the seven combinations below it.
- **Fragmentation and merged tracks are rare.** With NMS, a covered GT tracklet has 1.01 to 1.03 sightings (the baseline 1.06), and at most one sighting per index follows two annotated vehicles for a substantial part of its frames.
- **The number of distractors does not explain the ranking.** Unlabelled sightings range from 73 (YOLO26x + TrackTrack) to 368 (RT-DETRv2-R50 + FastTrack). RT-DETRv2-R50 + BoT-SORT has 317 of them and is within 0.003 of the best; YOLO26x + ByteTrack has 150 and is 0.017 below it. TrackTrack's small numbers of raw tracks and unlabelled sightings follow from its default thresholds (a track starts only from a detection scoring above 0.7).

### 4.1 The box from which the crops are cut

![Figure 3](results/figures/fig3_box_shape.png)

*Figure 3. Photo-search mAP of the 9 primary combinations against two measures of how far the tracker's box departs from the detection it follows: the share of sighting boxes whose IoU with the best detection of the frame is below 0.8 (left) and the median absolute difference of the log aspect ratios (right). Diagnostic added after the first evaluation.*

| Combination | Kalman filter state | Median IoU with the detection | Boxes with IoU < 0.8 | Median \|Δ log aspect ratio\| | 90th percentile | Median IoU with the own GT box |
|---|---|---:|---:|---:|---:|---:|
| YOLO26x + ByteTrack | x, y, aspect, height | 0.941 | 12.1 % | 0.034 | 0.196 | 0.549 |
| YOLO26x + BoT-SORT | x, y, width, height | 0.965 | 1.7 % | 0.008 | 0.043 | 0.571 |
| YOLO26x + FastTrack | x, y, aspect, height | 0.941 | 11.6 % | 0.035 | 0.192 | 0.549 |
| YOLO26x + TrackTrack | x, y, width, height | 0.990 | 0.0 % | 0.002 | 0.015 | 0.575 |
| RT-DETRv2-R50 + ByteTrack | x, y, aspect, height | 0.942 | 10.0 % | 0.036 | 0.170 | 0.554 |
| RT-DETRv2-R50 + BoT-SORT | x, y, width, height | 0.968 | 1.7 % | 0.007 | 0.035 | 0.573 |
| RT-DETRv2-R50 + FastTrack | x, y, aspect, height | 0.942 | 9.7 % | 0.036 | 0.167 | 0.554 |
| RT-DETRv2-R50 + TrackTrack | x, y, width, height | 0.992 | 0.0 % | 0.002 | 0.012 | 0.575 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | x, y, aspect, height | 0.940 | 11.8 % | 0.035 | 0.194 | 0.549 |

The GT boxes are drawn with a margin (about twice the area of a tight box), so the IoU with the own GT box is low for every combination; only its differences are informative.

- **The index stores the tracker's box, and the crops are cut from it** (`vehicle_search/README.md`, Section 2.2): the Kalman-filtered state of the track, not the detection it was matched to.
- **ByteTrack and FastTrack filter the box shape heavily.** In ultralytics 8.4.199 both use a Kalman filter on centre, aspect ratio and height, in which the aspect ratio has process-noise standard deviations of 0.01 (value) and 10⁻⁵ (velocity) against a measurement-noise standard deviation of 0.1; the filtered aspect ratio therefore follows the detections only slowly. BoT-SORT and TrackTrack use a filter on centre, width and height, in which width and height are filtered with noise proportional to their own size, like the position.
- **The split in box alignment matches the split in accuracy exactly.** 9.7 to 12.1 % of the ByteTrack and FastTrack boxes overlap their best detection with IoU below 0.8, against 0.0 to 1.7 % for BoT-SORT and TrackTrack; the median aspect-ratio error is 4 to 20 times larger, and the 90th percentile (0.17 to 0.20) means that a tenth of their boxes have an aspect ratio 18 to 22 % away from that of the detection. Crops cut from such boxes miss part of the vehicle or contain more background, and the 10 largest boxes, which form the sighting embedding, are selected by this box's area.
- **This is an explanation, not a proven cause.** The diagnostic was defined after the first evaluation, and the trackers also differ in their association. A direct test, cutting the crops from the matched detection instead of the tracker's box, needs a change of `vehicle_search` and new embeddings and was not run.

---

## 5. Effect of the NMS

| Combination without extra NMS | mAP | 95 % interval | − same with NMS | 95 % interval | − baseline | Queries without a correct sighting | Sightings | Raw tracks | GT tracklets covered | Sightings per covered GT tracklet | Unlabelled sightings | Unlabelled duplicates of a labelled sighting |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26x + ByteTrack (baseline) | 0.892 | 0.869–0.913 | −0.003 | −0.009 to +0.003 | — | 4 | 567 | 1,225 | 390 | 1.06 | 153 | 3 |
| YOLO26x + BoT-SORT | 0.910 | 0.887–0.930 | −0.001 | −0.004 to +0.001 | +0.018* | 3 | 566 | 1,208 | 395 | 1.05 | 153 | 2 |
| YOLO26x + FastTrack | 0.898 | 0.875–0.918 | +0.000 | −0.006 to +0.006 | +0.006* | 5 | 566 | 990 | 387 | 1.02 | 172 | 1 |
| YOLO26x + TrackTrack | 0.912 | 0.891–0.932 | +0.000 | −0.002 to +0.003 | +0.020* | 4 | 464 | 592 | 385 | 1.02 | 73 | 0 |
| RT-DETRv2-R50 + ByteTrack | 0.806 | 0.775–0.835 | −0.089* | −0.108 to −0.069 | −0.086* | 5 | 1,238 | 2,936 | 392 | 1.15 | 786 | 156 |
| RT-DETRv2-R50 + BoT-SORT | 0.804 | 0.775–0.832 | −0.104* | −0.127 to −0.084 | −0.088* | 5 | 1,274 | 2,740 | 398 | 1.15 | 815 | 184 |
| RT-DETRv2-R50 + FastTrack | 0.823 | 0.793–0.852 | −0.070* | −0.094 to −0.050 | −0.069* | 6 | 1,014 | 1,976 | 384 | 1.04 | 614 | 64 |
| RT-DETRv2-R50 + TrackTrack | 0.900 | 0.878–0.919 | −0.010* | −0.019 to −0.002 | +0.008 | 6 | 512 | 662 | 387 | 1.03 | 114 | 5 |

"− same with NMS" is the paired difference to the same detector and tracker with NMS at IoU 0.40 (Section 3). The last column is the duplicate diagnostic of Section 2.7. These combinations are never used for the choice.

- **With YOLO26x the NMS changes nothing measurable** (−0.003 to 0.000, none significant). It removes overlapping boxes that ByteTrack and BoT-SORT would otherwise turn into extra tracks (1,225 against 1,010 raw tracks for ByteTrack, 1,208 against 958 for BoT-SORT) and lowers fragmentation from 1.06 to 1.01 and from 1.05 to 1.02, but these extra tracks rarely survive the tracklet filter as separate sightings (567 against 543 and 566 against 544).
- **With RT-DETRv2-R50 the NMS is necessary.** At the score threshold of 0.1, RT-DETRv2-R50 returns 103 to 126 boxes per frame in cameras c006 and c009, against 22 to 23 for YOLO26x (`results/builds.json`). Without NMS, ByteTrack, BoT-SORT and FastTrack produce 1.3 to 1.8 times as many sightings as with it, 61 to 64 % of them unlabelled, and lose 0.070 to 0.104 mAP.
- **Many of the extra sightings are parallel tracks of the same vehicle.** 64 to 184 unlabelled sightings repeat a labelled sighting of the same camera. The GT labels come from a one-to-one matching per frame, so only one of two parallel tracks can take the vehicle's label; the other one counts as a wrong sighting although it shows the right vehicle at the same time. For a user, such a result is redundant rather than wrong, so this evaluation overstates the harm somewhat; the harm to the index (more sightings, repeated results) is real.
- **TrackTrack is nearly insensitive to the NMS** (−0.010, significant, against −0.070 to −0.104 for the other trackers). Its defaults use only detections scoring above 0.25 and start a track only above 0.7, and it suppresses new tracks that overlap existing ones, which acts like an NMS inside the tracker.

---

## 6. Linking

| Combination | Queries | Left out (no correct sighting in another camera) | mAP | 95 % interval | Rank-1 | Recall@5 |
|---|---:|---:|---:|---|---:|---:|
| YOLO26x + ByteTrack | 389 | 4 | 0.885 | 0.855–0.910 | 0.856 | 0.990 |
| YOLO26x + BoT-SORT | 398 | 3 | 0.902 | 0.877–0.927 | 0.867 | 0.992 |
| YOLO26x + FastTrack | 388 | 4 | 0.877 | 0.846–0.905 | 0.848 | 0.985 |
| YOLO26x + TrackTrack | 389 | 4 | 0.902 | 0.875–0.927 | 0.871 | 0.990 |
| RT-DETRv2-R50 + ByteTrack | 381 | 6 | 0.883 | 0.853–0.910 | 0.848 | 0.995 |
| RT-DETRv2-R50 + BoT-SORT | 393 | 4 | 0.910 | 0.885–0.933 | 0.878 | 1.000 |
| RT-DETRv2-R50 + FastTrack | 379 | 6 | 0.882 | 0.851–0.909 | 0.842 | 0.995 |
| RT-DETRv2-R50 + TrackTrack | 393 | 5 | 0.919 | 0.898–0.940 | 0.896 | 0.995 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 410 | 4 | 0.877 | 0.848–0.903 | 0.841 | 0.990 |
| YOLO26x + BoT-SORT, no extra NMS | 410 | 3 | 0.900 | 0.874–0.924 | 0.861 | 0.995 |
| YOLO26x + FastTrack, no extra NMS | 389 | 5 | 0.890 | 0.863–0.914 | 0.853 | 0.995 |
| YOLO26x + TrackTrack, no extra NMS | 387 | 4 | 0.906 | 0.882–0.930 | 0.876 | 0.990 |
| RT-DETRv2-R50 + ByteTrack, no extra NMS | 447 | 5 | 0.776 | 0.740–0.808 | 0.732 | 0.973 |
| RT-DETRv2-R50 + BoT-SORT, no extra NMS | 454 | 5 | 0.783 | 0.750–0.815 | 0.749 | 0.969 |
| RT-DETRv2-R50 + FastTrack, no extra NMS | 394 | 6 | 0.799 | 0.759–0.834 | 0.746 | 0.972 |
| RT-DETRv2-R50 + TrackTrack, no extra NMS | 392 | 6 | 0.901 | 0.875–0.924 | 0.880 | 0.980 |

Queries are the labelled sightings that have a correct sighting in another camera; the query set therefore differs between combinations, and no paired differences are computed.

- **Linking agrees with photo search.** The same four combinations lead (0.902 to 0.919), the ByteTrack and FastTrack combinations follow (0.877 to 0.885), and RT-DETRv2-R50 without NMS falls behind (0.776 to 0.799) except with TrackTrack.
- **The order within the leading four differs from photo search** (RT-DETRv2-R50 + TrackTrack first, the two YOLO26x combinations last). The intervals overlap widely, and the query sets differ, so this order is not evidence for either detector.

---

## 7. Sensitivity to the crop setting

![Figure 4](results/figures/fig4_crop_sensitivity.png)

*Figure 4. Photo-search mAP of the 9 primary combinations with three crop settings, all area-weighted and computed from the same cached candidate embeddings. Solid lines: NMS at IoU 0.40; dashed line: the baseline.*

| Combination | 10 largest (index) | 5 evenly spaced | 10 evenly spaced | 10 largest − 5 evenly spaced | 95 % interval | 10 largest − 10 evenly spaced | 95 % interval | Rank (10 largest / 5 even / 10 even) |
|---|---:|---:|---:|---:|---|---:|---|---|
| YOLO26x + ByteTrack | 0.895 | 0.877 | 0.881 | +0.018* | +0.004 to +0.031 | +0.013* | +0.005 to +0.023 | 7 / 5 / 8 |
| YOLO26x + BoT-SORT | 0.912 | 0.893 | 0.909 | +0.019* | +0.009 to +0.030 | +0.003 | −0.005 to +0.011 | 1 / 2 / 2 |
| YOLO26x + FastTrack | 0.897 | 0.875 | 0.884 | +0.022* | +0.010 to +0.035 | +0.014* | +0.004 to +0.025 | 5 / 6 / 5 |
| YOLO26x + TrackTrack | 0.911 | 0.894 | 0.907 | +0.017* | +0.006 to +0.028 | +0.004 | −0.005 to +0.012 | 2 / 1 / 3 |
| RT-DETRv2-R50 + ByteTrack | 0.895 | 0.866 | 0.882 | +0.028* | +0.015 to +0.042 | +0.013* | +0.004 to +0.022 | 6 / 8 / 7 |
| RT-DETRv2-R50 + BoT-SORT | 0.909 | 0.882 | 0.912 | +0.026* | +0.012 to +0.041 | −0.004 | −0.011 to +0.003 | 4 / 4 / 1 |
| RT-DETRv2-R50 + FastTrack | 0.893 | 0.865 | 0.883 | +0.029* | +0.017 to +0.041 | +0.010* | +0.001 to +0.020 | 8 / 9 / 6 |
| RT-DETRv2-R50 + TrackTrack | 0.910 | 0.884 | 0.903 | +0.026* | +0.012 to +0.041 | +0.007 | −0.003 to +0.017 | 3 / 3 / 4 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.892 | 0.872 | 0.879 | +0.020* | +0.008 to +0.032 | +0.013* | +0.004 to +0.022 | 9 / 7 / 9 |

The sighting embeddings of the index setting were recomputed from the cached candidate embeddings and equal the stored index embeddings exactly (largest absolute deviation 0), so the three settings differ only in the selection.

- **The ranking changes in detail but not in its groups.** Kendall's τ between the ranking of the index setting and that of either other setting is 0.72. The four BoT-SORT and TrackTrack combinations take ranks 1 to 4 under all three settings.
- **The rule's choice changes with the setting.** Applied with 5 evenly spaced crops, the rule chooses YOLO26x + TrackTrack (the best one under that setting); with 10 evenly spaced crops it chooses YOLO26x + BoT-SORT, although RT-DETRv2-R50 + BoT-SORT has the highest mAP there. In no setting is the baseline among the combinations not significantly below the best.
- **The gain of the 10 largest crops over 5 evenly spaced crops holds for every combination** (+0.017 to +0.029, all significant), with both detectors and all four trackers.
- **Against 10 evenly spaced crops, the gain depends on the tracker.** It is significant for the five ByteTrack and FastTrack combinations (+0.010 to +0.014) and not for the four BoT-SORT and TrackTrack combinations (−0.004 to +0.007). Selecting the largest boxes partly compensates for the distorted boxes of the first two trackers; with well-aligned boxes, 10 evenly spaced crops are about as good.

---

## 8. GT reference

| Gallery | Photo-search mAP | 95 % interval | Rank-1 | Recall@5 | Linking mAP |
|---|---:|---|---:|---:|---:|
| GT tracklets, 10 largest crops, area-weighted (reference) | 0.945 | 0.928–0.961 | 0.940 | 0.998 | 0.948 |
| GT tracklets, 5 evenly spaced crops | 0.934 | 0.916–0.951 | 0.931 | 0.998 | |
| GT tracklets, 10 evenly spaced crops | 0.940 | 0.922–0.957 | 0.940 | 0.998 | |
| YOLO26x + BoT-SORT, NMS 0.40 (rule's choice) | 0.912 | 0.889–0.932 | 0.898 | 0.989 | 0.902 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.892 | 0.869–0.913 | 0.873 | 0.984 | 0.877 |

The reference gallery is built from the 450 GT tracklets with the crop settings, embedder, selection and aggregation of the indexes (`vehicle_search`'s crop and embedding code applied to the GT boxes); the queries are the same 450 crops. Every query has a correct sighting in the reference gallery.

- **Detection and tracking cost 0.034 mAP with the rule's choice** (0.912 − 0.945, interval −0.050 to −0.018) and 0.053 with the baseline (interval −0.071 to −0.037). Both differences are significant. Even the best index stays clearly below a gallery without detection and tracking errors.
- **Agreement with the score of `experiments/matching_postprocessing`.** That experiment reports an S02 mAP of 0.943 for this checkpoint on GT tracklets. Its protocol also uses one crop as the query: of up to 10 evenly spaced GT crops per tracklet (longest side 320 px), the crop of the largest box is the query, and the area-weighted mean of all 10 crops is the gallery entry; the query's camera is excluded. Re-running exactly this protocol on crops cut by `vehicle_search` gives mAP 0.94301, Rank-1 0.93333 and Recall@5 0.99778, equal to the reported values to five decimals. This confirms that the embedder is loaded and applied as in the experiment that produced the checkpoint.
- **The reference row differs from 0.943 by 0.002**, because its query is the largest GT box over all frames, its crops have a longest side of 512 px, and its gallery uses the 10 largest of up to 30 candidates; the difference lies well within the interval of the reference row (0.928 to 0.961).

---

## 9. Build time

| Combination | Detection (shared) | Tracking | Tracklet filter | Crops | Embedding | Index | Total | Candidate crops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26x + ByteTrack | 112.7 | 6.1 | 0.1 | 13.0 | 98.5 | 0.4 | 230.8 | 13,991 |
| YOLO26x + BoT-SORT | 112.7 | 6.3 | 0.1 | 14.3 | 108.5 | 0.5 | 242.4 | 14,047 |
| YOLO26x + FastTrack | 112.7 | 7.2 | 0.1 | 12.8 | 98.6 | 0.4 | 231.8 | 14,317 |
| YOLO26x + TrackTrack | 112.7 | 6.4 | 0.0 | 13.2 | 81.0 | 0.4 | 213.7 | 11,923 |
| RT-DETRv2-R50 + ByteTrack | 217.0 | 13.9 | 0.2 | 12.9 | 118.4 | 0.4 | 362.8 | 18,520 |
| RT-DETRv2-R50 + BoT-SORT | 217.0 | 14.0 | 0.2 | 13.2 | 125.9 | 0.5 | 370.8 | 18,528 |
| RT-DETRv2-R50 + FastTrack | 217.0 | 17.1 | 0.2 | 13.3 | 144.7 | 0.5 | 392.8 | 19,673 |
| RT-DETRv2-R50 + TrackTrack | 217.0 | 11.2 | 0.1 | 13.7 | 90.3 | 0.4 | 332.7 | 12,939 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 112.7 | 5.8 | 0.1 | 19.5 | 110.0 | 0.6 | 248.7 | 14,562 |

Wall time in seconds for the 8,109 frames of S02, model loading included. Detection was computed once per detector (in the baseline build for YOLO26x and in the RT-DETRv2-R50 + ByteTrack build) and is added to every combination of that detector.

| Detector | Detection stage | Frames/s over the stage | c006 (includes model loading) | c007 | c008 | c009 | GPU during detection: median SM clock / highest temperature |
|---|---:|---:|---:|---:|---:|---:|---|
| YOLO26x | 112.7 s | 72.0 | 58.9 | 75.9 | 75.2 | 83.4 | 1,320 MHz / 84.8 °C |
| RT-DETRv2-R50 | 217.0 s | 37.4 | 49.3 | 28.4 | 29.6 | 52.6 | 1,282 MHz / 84.3 °C |

Frames per second include video decoding.

- **RT-DETRv2-R50 detection was partly measured under memory pressure.** While it processed c007 and c008, another process on the machine reduced the available RAM from 39 GB to 2 GB; on these two cameras it ran at 28 to 30 frames/s, against 49 to 53 frames/s on c006 and c009. No other build ran with less than 36 GB of available RAM. On c009, which neither measurement had disturbed, RT-DETRv2-R50 ran at 52.6 frames/s and YOLO26x at 83.4 frames/s, 0.63 times as fast.
- **The GPU ran hot.** During detection and embedding the median SM clock was 1.25 to 1.47 GHz, with highest temperatures of 83 to 88 °C (`results/builds.json`), below the clocks of a cool GPU. `vehicle_search/README.md` (Section 6.2) measured 88 frames/s for YOLO26x on S05 on the same machine; the absolute speeds here are therefore lower than the hardware allows, while both detectors ran at similar clocks (1,320 and 1,282 MHz).
- **After detection, embedding dominates.** The fine-tuned SigLIP2-B 384 embeds 129 to 166 candidate crops per second (JPEG decoding included), so the embedding time follows the number of candidate crops: TrackTrack, with the fewest sightings, is the fastest to embed with either detector, and RT-DETRv2-R50 without NMS and with ByteTrack, BoT-SORT or FastTrack (26,646 to 33,277 candidate crops) the slowest (182 to 227 s). Tracking takes 5 to 18 s and is not a cost factor.
- **The rule's choice costs no more than the baseline** (242 s against 249 s). An RT-DETRv2-R50 index takes 333 to 393 s.
- One secondary build (YOLO26x + BoT-SORT without NMS) was interrupted during its embedding stage. Its partial stage caches were deleted and it was rebuilt from the cached detections, so its record in `results/builds.json` covers complete runs of all stages after detection.

---

## 10. Conclusions

1. **The selection rule chose YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40.** It is 0.020 mAP above the baseline (significant) on S02 and costs no more to build. It is the combination to evaluate on S05.
2. **The tracker matters, the detector does not.** BoT-SORT and TrackTrack give 0.909 to 0.912 with either detector, ByteTrack and FastTrack 0.892 to 0.897 (the baseline included). RT-DETRv2-R50, the best detector by single-camera IDF1 in `experiments/detector_comparison`, gives no gain in search accuracy over YOLO26x and takes about twice as long to detect: the detector ranking by IDF1 does not carry over to search accuracy.
3. **The likely mechanism is the box from which the crops are cut.** Coverage, fragmentation, merged tracks and the number of distractors are similar or do not follow the accuracy; the shape of the tracker's Kalman-filtered box does. If this is the cause, cutting the crops from the matched detection would remove most of the difference between trackers. This is a hypothesis from a diagnostic defined after the results, and should be tested before it is relied on.
4. **The extra NMS is harmless with YOLO26x and necessary with RT-DETRv2-R50.** Without it, RT-DETRv2-R50 fills the index with parallel tracks of the same vehicles and loses 0.07 to 0.10 mAP with three of the four trackers.
5. **The choice between BoT-SORT and TrackTrack is not decided by S02.** The two differ by 0.001 with YOLO26x, and their order swaps with the crop setting. TrackTrack gives a smaller index with fewer distractors; BoT-SORT covers slightly more GT tracklets. The S05 evaluation of the chosen combination does not settle this either, since it evaluates one combination only.
6. **The 10 largest crops remain the better selection** for every combination tested here, confirming the setting of `experiments/crop_selection` on detected tracklets of other trackers and another detector.

---

## 11. Limitations

- **The Re-ID checkpoint was selected on S02.** Absolute S02 accuracy is therefore optimistic, for every combination and for the GT reference alike. The comparison between combinations uses the same embedder and the same queries, so this bias is shared, but S02 numbers should not be read as the expected accuracy on new footage; S05 is reserved for that.
- **S02 is small.** It has 4 cameras and 145 vehicles, so the bootstrap over vehicles gives wide intervals, and differences of about one percentage point of mAP cannot be separated. "Not significantly below the best" means "not distinguishable on S02", not "equal".
- **The trackers run on cached boxes.** No motion compensation is applied (the cameras are static), no appearance features are used, and TrackTrack runs without its step that recovers boxes suppressed by the detector's NMS, which needs the raw detector outputs. TrackTrack and BoT-SORT are therefore evaluated in a reduced form.
- **All trackers use their ultralytics default parameters.** These differ between trackers: TrackTrack ignores detections with a score of 0.25 or less and starts a track only from a detection scoring above 0.7, whereas ByteTrack, BoT-SORT and FastTrack use every detection above 0.1 (the detector threshold) and start tracks from 0.25. No tracker parameter was tuned for these detectors or for S02.
- **The photo query is a GT crop from the same videos.** It is the largest GT box of a tracklet, cut from the footage that the index is built from. A user's photo differs in resolution, angle and lighting, and is not taken at the same moment as a sighting in the index.
- **The candidate list was shortlisted from single-camera comparisons.** The two detectors and the NMS threshold come from `experiments/detector_comparison`, which ranked them by single-camera IDF1; a detector or threshold that IDF1 rated low but that would give a better index was not tested.
- **Merged sightings are counted only between annotated vehicles.** The GT annotates only vehicles seen by two or more cameras, so a track that switches between an annotated vehicle and an unannotated one is not counted as merged, and the label rule decides alone whether such a sighting is correct.
- **Build times were measured on a shared machine.** The GPU ran one job at a time, but other processes used the CPU and RAM during some builds: RT-DETRv2-R50 detection ran under memory pressure on two of the four cameras (Section 9), and the GPU ran at reduced clocks because of its temperature. Relative costs are more reliable than absolute speeds.
- **The explanations of Sections 4.1 and 5 come from diagnostics defined after the first evaluation.** The box-alignment, duplicate and uncovered-tracklet measures were added to explain the results; they did not influence the choice, and the mechanism they suggest (crops cut from distorted tracker boxes) was not tested directly.
- **Parallel tracks of the right vehicle count as wrong sightings.** The GT labels come from a one-to-one matching per frame, so a second track on the same vehicle stays unlabelled. This penalises combinations that produce duplicates, mainly RT-DETRv2-R50 without NMS (Section 5).

---

## 12. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment; depends on `vehicle_search` (editable) |
| `common.py` | The 16 combinations, the build configuration of each, paths |
| `build_indexes.py` | Builds the S02 index of one combination with `vehicle_search` and records the wall time per stage and the GPU state in `results/builds.json` |
| `queries.py` | Photo-search query crops, GT reference crops and the crops of the `experiments/matching_postprocessing` protocol, embedded with the fine-tuned embedder |
| `evaluate.py` | Photo search, linking, index metrics and diagnostics, bootstrap intervals, the selection rule, crop sensitivity, the GT reference and the check against `experiments/matching_postprocessing` |
| `plot_results.py` | Figures |
| `results/eval.json` | All aggregate results: per combination photo search and linking with intervals and paired differences, index metrics, timing, crop sensitivity, GT reference, the selection rule and its outcome |
| `results/per_query_ap.json` | Per-query photo-search AP of every combination, crop setting and the GT reference |
| `results/builds.json` | Build record of every index: wall time per stage and per camera, GPU state, counts, cache keys, model provenance, tracker parameters |
| `results/queries.json` | Query and reference crop counts, query crop sizes, embedder settings and embedding throughput |
| `results/figures/` | Figure 1 (`fig1_photo_search.png`), Figure 2 (`fig2_index_metrics.png`), Figure 3 (`fig3_box_shape.png`), Figure 4 (`fig4_crop_sensitivity.png`) |

The indexes, the stage caches and the query embeddings are build outputs under `cache/` and are not committed.
