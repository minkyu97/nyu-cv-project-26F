# Detector and tracker chosen by search accuracy

The search index stores one embedding per sighting, and a sighting is a tracklet produced by a detector and a tracker. The earlier comparison in `experiments/detector_comparison` ranks detectors and trackers by single-camera IDF1 on frame subsets, a score that ignores every prediction without an overlapping GT box and never measures search. This experiment chooses the detector and the tracker by what the system is for: the search accuracy of the index that each combination produces on S02.

| Question | Section |
|---|---|
| Which detector × tracker combination gives the most accurate photo search? Which one does the fixed selection rule choose? Does the answer depend on how missed GT tracklets are counted? | 3 |
| How do the indexes differ (coverage, fragmentation, merged sightings, distractors), and does this explain the accuracy? | 4 |
| What does the extra NMS before tracking change? | 5 |
| Do the conclusions hold for cross-camera linking? | 6 |
| Does the ranking depend on the crop setting? | 7 |
| How far is each index from a gallery of GT tracklets, and why? | 8 |
| What does each combination cost to build? | 9 |

---

## 1. Summary

All results are on S02 (4 cameras, 145 vehicles, 450 photo-search queries). mAP is on a 0–1 scale, so 0.02 is two percentage points. Differences are paired differences on the same queries, with 95 % intervals from a bootstrap over vehicles; * marks a difference whose interval excludes zero (Section 2.5).

**The selection rule chose YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40 before tracking.** Under the pre-registered photo-search metric, the baseline (YOLO26x + ByteTrack without extra NMS) is significantly below the best combination (−0.020, interval −0.032 to −0.009), so step 3 of the rule applied: four combinations are not significantly below the best, two of them with YOLO26x, and of these two BoT-SORT has the higher mAP (0.912 against 0.911 for TrackTrack).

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

All rows except the baseline apply class-agnostic NMS at IoU 0.40 before tracking. Pre-registered metric (Section 2.5). Queries without a correct sighting are out of 450 and score AP = 0. GT tracklets covered are out of 450. Build time is the wall time of all stages, including detection (113 s for YOLO26x and 217 s for RT-DETRv2-R50), which is computed once per detector and shared by its combinations (Section 9). The definitions of the index metrics are in Section 2.7.

The pre-registered metric normalises the AP of a query by the correct sightings that the index contains, so a GT tracklet that the index misses in one camera costs nothing as long as the vehicle has a correct sighting in another camera. Supplementary metrics added after the first results count such misses (Section 3.3). The rule's outcome under each metric:

| Metric | Best | Not significantly below the best | Baseline among them | Step applied | Rule's choice |
|---|---|---|---|---:|---|
| Primary (pre-registered) | YOLO26x + BoT-SORT | YOLO26x + BoT-SORT, YOLO26x + TrackTrack, RT-DETRv2-R50 + BoT-SORT, RT-DETRv2-R50 + TrackTrack | no | 3 | YOLO26x + BoT-SORT |
| A (added after the first results) | YOLO26x + BoT-SORT | YOLO26x + BoT-SORT, RT-DETRv2-R50 + BoT-SORT, RT-DETRv2-R50 + TrackTrack | no | 3 | YOLO26x + BoT-SORT |
| B (added after the first results) | YOLO26x + BoT-SORT | YOLO26x + BoT-SORT, RT-DETRv2-R50 + BoT-SORT, RT-DETRv2-R50 + TrackTrack | no | 3 | YOLO26x + BoT-SORT |
| B′, a variant of B (added after the first results) | YOLO26x + BoT-SORT | YOLO26x + BoT-SORT, RT-DETRv2-R50 + BoT-SORT, RT-DETRv2-R50 + TrackTrack, YOLO26x + ByteTrack, no extra NMS (baseline) | yes | 2 | YOLO26x + ByteTrack, no extra NMS (baseline) |

B′ is a variant of metric B, added like A and B after the first results, that divides by the larger of two counts instead of their sum, so that extra fragments in one camera can offset a GT tracklet missed in another (Section 3.3).

| Question | Result |
|---|---|
| Detector or tracker (Section 3) | Under the pre-registered metric the tracker decides and the detector does not: with NMS, BoT-SORT and TrackTrack are 0.017 to 0.020 above the baseline with either detector (all significant), ByteTrack and FastTrack 0.001 to 0.005 (none significant), and with the same tracker the two detectors differ by 0.004 or less. Under metrics A and B, which count missed GT tracklets, YOLO26x + BoT-SORT stays first, RT-DETRv2-R50 + BoT-SORT and RT-DETRv2-R50 + TrackTrack are not significantly below it, and YOLO26x + TrackTrack falls to the level of the baseline (0.020 below YOLO26x + BoT-SORT, significant). |
| Missed GT tracklets (Section 3.3) | 133 to 156 of the 450 queries have a vehicle with at least one GT tracklet in another camera that the index does not contain. Metric A is 0.10 to 0.12 lower than the pre-registered metric, and its ranking follows coverage (rank correlation 0.85 against 0.28). The rule chooses YOLO26x + BoT-SORT under A and B; under the variant B′ the baseline is not significantly below the best (−0.014, interval −0.035 to +0.005) and the rule would keep the baseline. |
| What separates the trackers (Section 4) | Two things. The box from which the crops are cut: ByteTrack and FastTrack filter the aspect ratio of the box strongly, and 9.7 to 12.1 % of their boxes overlap the best detection of the frame with IoU below 0.8, against 0.0 to 1.7 % for BoT-SORT and TrackTrack (a diagnostic added after the first results). And coverage: TrackTrack's default thresholds give the fewest sightings and, with YOLO26x, 9 fewer covered GT tracklets than BoT-SORT. |
| Extra NMS (Section 5) | No effect with YOLO26x (−0.003 to 0.000 under the pre-registered metric, none significant). Needed with RT-DETRv2-R50: without it, ByteTrack, BoT-SORT and FastTrack produce 1.3 to 1.8 times as many sightings, many of them parallel tracks of the same vehicle, and lose 0.070 to 0.104 mAP; TrackTrack loses 0.010. |
| Linking (Section 6) | The four BoT-SORT and TrackTrack combinations lead (mAP 0.902 to 0.919, baseline 0.877). Not used for the choice. |
| Crop setting (Section 7) | The four BoT-SORT and TrackTrack combinations rank first under all three crop settings. The 10 largest crops beat 5 evenly spaced crops for every combination (+0.017 to +0.029, all significant); against 10 evenly spaced crops they are better only with ByteTrack and FastTrack. |
| GT reference (Section 8) | A gallery of GT tracklets reaches 0.945. Measured with metric A, which counts the GT tracklets an index misses, the rule's choice is 0.136 below it: 0.023 from ranking and 0.114 from coverage. Most of the missed GT tracklets are shorter than the 10-frame minimum of the tracklet filter. |
| Cost (Section 9) | Detection: YOLO26x 72 frames/s, RT-DETRv2-R50 37 frames/s over the whole stage, partly measured while another process strained the machine; on the undisturbed camera c009, 83.4 against 52.6 frames/s. Builds take 214 to 393 s; the rule's choice takes 242 s, the baseline 249 s. |

**Conclusions**
- **Rule's choice: YOLO26x + BoT-SORT, NMS at IoU 0.40.** It is the combination to evaluate on S05. It is the best combination under every metric computed here.
- **Its advantage over the baseline depends on how missed GT tracklets are counted.** It is +0.020 and significant under the pre-registered metric and under metrics A and B, and +0.014 and not significant under the variant B′, under which the rule would keep the baseline.
- **The gain over the baseline comes from the tracker, not from the NMS.** YOLO26x + BoT-SORT without NMS is within 0.001 of the same combination with NMS under the pre-registered metric and 0.002 above it under metric A.
- **YOLO26x + TrackTrack is not equivalent to YOLO26x + BoT-SORT.** The two are tied under the pre-registered metric (−0.001), which does not count missed GT tracklets, but TrackTrack is 0.019 to 0.020 below under A, B and B′ (all significant): it covers 9 fewer GT tracklets.
- **RT-DETRv2-R50 brings no accuracy** over YOLO26x with any tracker and takes longer to detect: 1.9 times as long over the whole stage, and 1.6 times as long per frame on the one camera that neither measurement had disturbed.
- **Observation:** the box diagnostics point to the box from which the crops are cut. If they are right, cutting crops from the matched detection instead of the Kalman-filtered box could give BoT-SORT's ranking quality with any tracker. This was not tested.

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

**Provenance of the checkpoint.** The checkpoint was retrained with the code of `experiments/matching_postprocessing`. The run that produced it evaluated it on GT tracklets with that experiment's protocol and cosine similarity: S02 mAP 0.943 and Rank-1 0.933, S05 mAP 0.716 and Rank-1 0.813. These values and the training settings are copied from the records of that run into `results/checkpoint_records.json`. They are not part of the committed results of `experiments/matching_postprocessing`, which describe an earlier SigLIP2-B 384 checkpoint with a different SHA-256. Section 8 reproduces the S02 values.

### 2.5 Evaluation protocols
| Protocol | Query | Gallery | Use |
|---|---|---|---|
| **Photo search** (primary) | One crop per GT tracklet (450): the crop of its largest GT box over all frames, cut with the crop settings of the index (5 % margin, longest side 512 px, JPEG quality 92) by the crop code of `vehicle_search`, embedded with the same embedder. The queries are fixed once and identical for every combination. | All sightings of the index in the other cameras, including sightings without a GT label, which act as distractors | Choice of the combination |
| **Linking** (secondary) | Each sighting with a GT label, represented by its index embedding | All sightings of the index in the other cameras | Reported, not used for the choice |

- **Correct sighting:** a sighting whose GT label (`gt_labels.json` of the index, the rule of `vehicle_search/README.md`, Section 2.7) is the query's vehicle.
- **Pre-registered photo-search metric:** the AP of a query is computed over the ranked gallery with every correct sighting as a positive, and is **normalised by the number of correct sightings that the index contains**. A GT tracklet of the query's vehicle that the index misses in one camera is therefore not penalised as long as another camera has a correct sighting.
- **Queries without a correct sighting:** in photo search, a query whose vehicle has no correct sighting in the gallery scores AP = 0, Rank-1 = 0 and Recall@5 = 0. It is never dropped, because dropping it would reward a combination that misses vehicles. Every result gives the number of such queries out of 450. In linking, as in `experiments/crop_selection`, a query without a correct sighting in another camera is left out, so the query set differs between combinations.
- **Metrics:** mAP (primary), Rank-1 (a correct sighting ranked first) and Recall@5 (a correct sighting among the first five).
- **Uncertainty:** 95 % intervals from 1,000 bootstrap resamples of the 145 vehicles; a resample keeps all queries of each drawn vehicle. All combinations are evaluated on the same resamples, so differences between two combinations are paired (each minus the baseline and each minus the best). A difference is called significant when its interval excludes zero (marked * in the tables; `significant` in `results/eval.json`). Some differences have an interval bound within 0.001 of zero (`near_zero` in `results/eval.json`); their marks, with or without *, are not robust to the resampling (Section 11).

**Supplementary photo-search metrics, added after the first results.** They do not replace the pre-registered metric or the rule's outcome; the rule is applied under each of them as an observation. The relevant set of a query is its vehicle's GT tracklets in the other cameras.

| Metric | Definition |
|---|---|
| A, GT-tracklet-normalised | A GT tracklet is retrieved at the rank of its first correct sighting; later sightings of the same GT tracklet are removed from the ranking (neither a hit nor a miss); a GT tracklet without any sighting is never retrieved. AP = sum of the precision at each retrieved GT tracklet ÷ the number of the vehicle's GT tracklets in the other cameras. |
| B, fragments as positives | Every correct sighting is a positive, ranked as in the pre-registered metric, and the number of the vehicle's other-camera GT tracklets without any sighting is added to the denominator: AP = sum of the precision at each correct sighting ÷ (correct sightings + missed GT tracklets). |
| B′, a variant of B | As B, but divided by the larger of the number of correct sightings and the number of the vehicle's other-camera GT tracklets, so that extra fragments in one camera can offset a GT tracklet missed in another. Reported for comparison; B is the main definition because it counts every missed GT tracklet in the denominator. |

Rank-1 and Recall@5 are the same under all three metrics as under the pre-registered one: the first correct sighting of a ranking is never removed, and no sighting before it is.

### 2.6 Selection rule
The rule was written into `evaluate.py` and into this section before any search result was computed; the repository history does not show this order, because the experiment was committed in one step after the analysis. `results/eval_first_run.json` is the unchanged output of the first evaluation run, and every later run of `evaluate.py` checks that its photo-search results and the rule's outcome are identical to it (`first_run_check` in `results/eval.json`). That file still carries the field `fixed_before_results` written by the first version of `evaluate.py`; later runs record an `order` note instead, because no result file can show when the rule was written.

1. Among the 9 primary combinations, take those whose photo-search mAP is not significantly below the best one (the upper end of the 95 % interval of the paired difference to the best is not negative).
2. If the baseline is among them, choose the baseline.
3. Otherwise prefer YOLO26x over RT-DETRv2-R50, then the tracker with the highest photo-search mAP.

The rule favours the baseline because it is the configuration already in use; a change has to be supported by a significant difference. After the first evaluation, the code of the rule was moved into a function so that it could also be applied to the crop settings of Section 7 and to the supplementary metrics; its output under the pre-registered metric is unchanged.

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

*Figure 1. Pre-registered photo-search mAP of all 16 combinations with 95 % bootstrap intervals (left) and the paired difference to the baseline (right). Filled markers: NMS at IoU 0.40 before tracking (the 8 primary combinations); hollow markers: no extra NMS (the baseline and the 7 secondary combinations, Section 5).*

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

The 9 primary combinations, ordered by the pre-registered mAP; all but the baseline with NMS at IoU 0.40. "− best" is the paired mAP difference to YOLO26x + BoT-SORT. The last column is the mAP over the 444 to 447 queries that have a correct sighting in the gallery; it is a diagnostic and not used for the choice.

### 3.1 What the selection rule chose
1. The best combination is YOLO26x + BoT-SORT (0.912). Three others are not significantly below it: YOLO26x + TrackTrack, RT-DETRv2-R50 + TrackTrack and RT-DETRv2-R50 + BoT-SORT. The other five, including the baseline, are significantly below it (−0.014 to −0.020).
2. The baseline is not among the four.
3. Two of the four use YOLO26x; of these, BoT-SORT has the higher mAP (0.912 against 0.911). **The rule chose YOLO26x + BoT-SORT with NMS at IoU 0.40.**

### 3.2 Observations under the pre-registered metric
- **Two groups, separated by the tracker.** The BoT-SORT and TrackTrack combinations reach 0.909 to 0.912, the ByteTrack and FastTrack combinations 0.892 to 0.897. The group a combination falls in does not depend on the detector: with the same tracker, YOLO26x and RT-DETRv2-R50 differ by 0.004 or less.
- **Under this metric the differences are in the ranking of the sightings that exist.** Every combination leaves only 3 to 6 of the 450 queries without any correct sighting, and the mAP over the queries that have one shows the same two groups (0.917 to 0.920 against 0.900 to 0.907). By construction the metric does not see GT tracklets that the index misses while another camera has the vehicle; Section 3.3 counts them.
- **The gain is spread over many queries.** Against the baseline, the rule's choice has a higher AP on 78 queries, a lower AP on 35 and the same AP on 337 (`results/per_query_ap.json`).
- **Recall@5 is close to saturation** (0.982 to 0.989 for all nine): almost every vehicle has a correct sighting among the first five results. The differences between combinations lie in the order of the correct sightings and in Rank-1 (0.873 to 0.898).
- **YOLO26x + BoT-SORT and YOLO26x + TrackTrack are tied under this metric** (−0.001, interval −0.012 to +0.010); the rule's preference for the higher point estimate decides between them. Section 3.3 shows that they are not tied once missed GT tracklets are counted.

### 3.3 Supplementary metrics: counting missed GT tracklets (added after the first results)

![Figure 5](results/figures/fig5_metrics.png)

*Figure 5. mAP of the 9 primary combinations under the pre-registered metric and the three supplementary metrics (Section 2.5), with 95 % bootstrap intervals; the ring marks the combination that the selection rule chooses under each metric. Note the different x-axis range of the first panel.*

**Metric A** (GT-tracklet-normalised):

| Combination | mAP | 95 % interval | − baseline | 95 % interval | − best | 95 % interval | Queries whose vehicle has a GT tracklet without any sighting | Primary metric |
|---|---:|---|---:|---|---:|---|---:|---:|
| YOLO26x + BoT-SORT | 0.809 | 0.778–0.840 | +0.020* | +0.002 to +0.041 | — | — | 133 | 0.912 |
| RT-DETRv2-R50 + BoT-SORT | 0.802 | 0.769–0.834 | +0.013 | −0.007 to +0.034 | −0.007 | −0.019 to +0.004 | 136 | 0.909 |
| RT-DETRv2-R50 + TrackTrack | 0.798 | 0.765–0.830 | +0.009 | −0.011 to +0.029 | −0.011 | −0.028 to +0.004 | 142 | 0.910 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.789 | 0.758–0.820 | — | — | −0.020* | −0.041 to −0.002 | 139 | 0.892 |
| YOLO26x + TrackTrack | 0.789 | 0.755–0.821 | −0.000 | −0.019 to +0.020 | −0.020* | −0.037 to −0.005 | 147 | 0.911 |
| YOLO26x + ByteTrack | 0.787 | 0.754–0.819 | −0.002 | −0.009 to +0.003 | −0.022* | −0.044 to −0.005 | 141 | 0.895 |
| YOLO26x + FastTrack | 0.787 | 0.754–0.818 | −0.003 | −0.011 to +0.004 | −0.023* | −0.043 to −0.007 | 143 | 0.897 |
| RT-DETRv2-R50 + ByteTrack | 0.779 | 0.743–0.813 | −0.010 | −0.027 to +0.006 | −0.030* | −0.051 to −0.013 | 150 | 0.895 |
| RT-DETRv2-R50 + FastTrack | 0.771 | 0.735–0.807 | −0.018* | −0.034 to −0.002 | −0.038* | −0.060 to −0.019 | 156 | 0.893 |

"Queries whose vehicle has a GT tracklet without any sighting" counts the queries for which the index misses at least one of the vehicle's GT tracklets in the other cameras (of 450). "− best" is the difference to YOLO26x + BoT-SORT, the best combination under this metric.

**Metric B** (fragments as positives, missed GT tracklets added to the denominator):

| Combination | mAP | 95 % interval | − baseline | 95 % interval | − best | 95 % interval |
|---|---:|---|---:|---|---:|---|
| YOLO26x + BoT-SORT | 0.809 | 0.778–0.840 | +0.020* | +0.002 to +0.040 | — | — |
| RT-DETRv2-R50 + BoT-SORT | 0.802 | 0.769–0.834 | +0.014 | −0.007 to +0.035 | −0.007 | −0.018 to +0.004 |
| RT-DETRv2-R50 + TrackTrack | 0.799 | 0.765–0.830 | +0.010 | −0.011 to +0.030 | −0.010 | −0.027 to +0.004 |
| YOLO26x + TrackTrack | 0.789 | 0.756–0.821 | +0.001 | −0.019 to +0.020 | −0.020* | −0.037 to −0.005 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.789 | 0.758–0.820 | — | — | −0.020* | −0.040 to −0.002 |
| YOLO26x + ByteTrack | 0.786 | 0.754–0.819 | −0.002 | −0.009 to +0.003 | −0.023* | −0.044 to −0.005 |
| YOLO26x + FastTrack | 0.786 | 0.754–0.817 | −0.002 | −0.011 to +0.005 | −0.023* | −0.043 to −0.007 |
| RT-DETRv2-R50 + ByteTrack | 0.778 | 0.742–0.812 | −0.011 | −0.028 to +0.006 | −0.031* | −0.052 to −0.014 |
| RT-DETRv2-R50 + FastTrack | 0.771 | 0.735–0.807 | −0.017* | −0.034 to −0.001 | −0.038* | −0.059 to −0.020 |

**Metric B′** (a variant of B: divided by the larger of the two counts):

| Combination | mAP | 95 % interval | − baseline | 95 % interval | − best | 95 % interval |
|---|---:|---|---:|---|---:|---|
| YOLO26x + BoT-SORT | 0.809 | 0.778–0.840 | +0.014 | −0.005 to +0.035 | — | — |
| RT-DETRv2-R50 + BoT-SORT | 0.803 | 0.770–0.835 | +0.008 | −0.015 to +0.030 | −0.006 | −0.017 to +0.004 |
| RT-DETRv2-R50 + TrackTrack | 0.799 | 0.767–0.831 | +0.004 | −0.019 to +0.026 | −0.010 | −0.027 to +0.005 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.795 | 0.767–0.826 | — | — | −0.014 | −0.035 to +0.005 |
| YOLO26x + TrackTrack | 0.790 | 0.757–0.821 | −0.005 | −0.027 to +0.016 | −0.019* | −0.036 to −0.004 |
| YOLO26x + ByteTrack | 0.786 | 0.754–0.819 | −0.009* | −0.019 to −0.001 | −0.023* | −0.045 to −0.006 |
| YOLO26x + FastTrack | 0.786 | 0.754–0.817 | −0.009* | −0.020 to −0.000 | −0.023* | −0.043 to −0.007 |
| RT-DETRv2-R50 + ByteTrack | 0.778 | 0.742–0.812 | −0.017 | −0.037 to +0.001 | −0.032* | −0.052 to −0.014 |
| RT-DETRv2-R50 + FastTrack | 0.772 | 0.736–0.807 | −0.024* | −0.041 to −0.006 | −0.038* | −0.059 to −0.020 |

- **Missed GT tracklets are common.** For 133 to 156 of the 450 queries, the index misses at least one of the vehicle's GT tracklets in the other cameras. Metric A is accordingly 0.10 to 0.12 below the pre-registered metric for every combination.
- **Under A and B the ranking follows coverage.** The rank correlation between GT tracklets covered and mAP over the 9 primary combinations is 0.85 under A and 0.79 under B, against 0.28 under the pre-registered metric.
- **YOLO26x + BoT-SORT stays the best combination,** and the rule chooses it under A and B as well; the set of combinations not significantly below it shrinks to the two BoT-SORT combinations and RT-DETRv2-R50 + TrackTrack.
- **YOLO26x + TrackTrack drops to the level of the baseline.** Under A it is 0.020 below YOLO26x + BoT-SORT (interval −0.037 to −0.005) and equal to the baseline (−0.000, interval −0.019 to +0.020); B gives the same picture. Its ranking quality is as good as BoT-SORT's (Section 8), but it covers 385 GT tracklets against 394, and the pre-registered metric does not count the difference.
- **The baseline is significantly below the best under A and B** (−0.020, intervals −0.041 to −0.002 and −0.040 to −0.002), but not under the variant B′ (−0.014, interval −0.035 to +0.005), under which the rule would keep the baseline. B′ divides by the larger of the correct-sighting count and the GT-tracklet count, so the baseline's extra fragments (1.06 sightings per covered GT tracklet, the most of the nine) offset part of its missed GT tracklets: its B′ is 0.006 above its A, while that of YOLO26x + BoT-SORT equals its A. The preference for BoT-SORT over the baseline therefore holds under three of the four metrics and depends on how fragments and misses are traded off.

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

- **Coverage is limited by short GT tracklets.** The nine indexes cover 379 to 394 of the 450 GT tracklets. The 56 to 71 uncovered GT tracklets have a median length of 5 to 8 frames, against 30 for the covered ones; 35 to 42 of them are shorter than the 10-frame minimum of the tracklet filter (61 of the 450 GT tracklets are), and 31 to 35 are in camera c008.
- **Whether coverage matters depends on the metric.** Under the pre-registered metric it barely does (rank correlation 0.28 with mAP), because a missed GT tracklet costs nothing while the vehicle has a correct sighting in another camera. Under metrics A and B it does (0.85 and 0.79; Section 3.3): YOLO26x + TrackTrack, second under the pre-registered metric with 385 covered GT tracklets, falls to fifth under A, and YOLO26x + BoT-SORT, with the highest coverage (394), stays first.
- **Fragmentation and merged tracks are rare.** With NMS, a covered GT tracklet has 1.01 to 1.03 sightings (the baseline 1.06), and at most one sighting per index follows two annotated vehicles for a substantial part of its frames.
- **The number of distractors does not explain the ranking.** Unlabelled sightings range from 73 (YOLO26x + TrackTrack) to 368 (RT-DETRv2-R50 + FastTrack). RT-DETRv2-R50 + BoT-SORT has 317 of them and is within 0.003 of the best under the pre-registered metric and within 0.007 under A; YOLO26x + ByteTrack has 150 and is 0.017 and 0.022 below. TrackTrack's small numbers of raw tracks and unlabelled sightings follow from its default thresholds (a track starts only from a detection scoring above 0.7); the same thresholds cost it coverage.

### 4.1 The box from which the crops are cut

![Figure 3](results/figures/fig3_box_shape.png)

*Figure 3. Pre-registered photo-search mAP of the 9 primary combinations against two measures of how far the tracker's box departs from the detection it follows: the share of sighting boxes whose IoU with the best detection of the frame is below 0.8 (left) and the median absolute difference of the log aspect ratios (right). Diagnostic added after the first evaluation.*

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
- **The split in box alignment matches the split in ranking quality.** 9.7 to 12.1 % of the ByteTrack and FastTrack boxes overlap their best detection with IoU below 0.8, against 0.0 to 1.7 % for BoT-SORT and TrackTrack; the median aspect-ratio error is 4 to 20 times larger, and the 90th percentile (0.17 to 0.20) means that a tenth of their boxes have an aspect ratio 18 to 22 % away from that of the detection. Crops cut from such boxes miss part of the vehicle or contain more background, and the 10 largest boxes, which form the sighting embedding, are selected by this box's area. The ranking loss of Section 8, which holds coverage fixed, shows the same split (−0.030 to −0.034 for ByteTrack and FastTrack, −0.022 to −0.024 for BoT-SORT and TrackTrack).
- **This is an explanation, not a proven cause.** The diagnostic was defined after the first evaluation, and the trackers also differ in their association. A direct test, cutting the crops from the matched detection instead of the tracker's box, needs a change of `vehicle_search` and new embeddings and was not run. The queries are cut from padded GT boxes (Section 8), so a tracker box that is looser or tighter than the detection may also match them better or worse for reasons unrelated to tracking.

---

## 5. Effect of the NMS

| Combination without extra NMS | mAP | 95 % interval | − same with NMS | 95 % interval | − baseline | Metric A | Metric A − same with NMS | Queries without a correct sighting | Sightings | Raw tracks | GT tracklets covered | Sightings per covered GT tracklet | Unlabelled sightings | Unlabelled duplicates of a labelled sighting |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26x + ByteTrack (baseline) | 0.892 | 0.869–0.913 | −0.003 | −0.009 to +0.003 | — | 0.789 | +0.002 | 4 | 567 | 1,225 | 390 | 1.06 | 153 | 3 |
| YOLO26x + BoT-SORT | 0.910 | 0.887–0.930 | −0.001 | −0.004 to +0.001 | +0.018* | 0.811 | +0.002 | 3 | 566 | 1,208 | 395 | 1.05 | 153 | 2 |
| YOLO26x + FastTrack | 0.898 | 0.875–0.918 | +0.000 | −0.006 to +0.006 | +0.006* | 0.785 | −0.001 | 5 | 566 | 990 | 387 | 1.02 | 172 | 1 |
| YOLO26x + TrackTrack | 0.912 | 0.891–0.932 | +0.000 | −0.002 to +0.003 | +0.020* | 0.790 | +0.001 | 4 | 464 | 592 | 385 | 1.02 | 73 | 0 |
| RT-DETRv2-R50 + ByteTrack | 0.806 | 0.775–0.835 | −0.089* | −0.108 to −0.069 | −0.086* | 0.731 | −0.048* | 5 | 1,238 | 2,936 | 392 | 1.15 | 786 | 156 |
| RT-DETRv2-R50 + BoT-SORT | 0.804 | 0.775–0.832 | −0.104* | −0.127 to −0.084 | −0.088* | 0.740 | −0.062* | 5 | 1,274 | 2,740 | 398 | 1.15 | 815 | 184 |
| RT-DETRv2-R50 + FastTrack | 0.823 | 0.793–0.852 | −0.070* | −0.094 to −0.050 | −0.069* | 0.729 | −0.042* | 6 | 1,014 | 1,976 | 384 | 1.04 | 614 | 64 |
| RT-DETRv2-R50 + TrackTrack | 0.900 | 0.878–0.919 | −0.010* | −0.019 to −0.002 | +0.008 | 0.791 | −0.007 | 6 | 512 | 662 | 387 | 1.03 | 114 | 5 |

"− same with NMS" is the paired difference to the same detector and tracker with NMS at IoU 0.40 under the pre-registered metric; "Metric A − same with NMS" the same difference under metric A (Section 3.3). The last column is the duplicate diagnostic of Section 2.7. These combinations are never used for the choice.

- **With YOLO26x the NMS changes nothing measurable** (−0.003 to 0.000 under the pre-registered metric and −0.001 to +0.002 under metric A, none significant). It removes overlapping boxes that ByteTrack and BoT-SORT would otherwise turn into extra tracks (1,225 against 1,010 raw tracks for ByteTrack, 1,208 against 958 for BoT-SORT) and lowers fragmentation from 1.06 to 1.01 and from 1.05 to 1.02, but these extra tracks rarely survive the tracklet filter as separate sightings (567 against 543 and 566 against 544).
- **With RT-DETRv2-R50 the NMS is necessary.** At the score threshold of 0.1, RT-DETRv2-R50 returns 103 to 126 boxes per frame in cameras c006 and c009, against 22 to 23 for YOLO26x (`results/builds.json`). Without NMS, ByteTrack, BoT-SORT and FastTrack produce 1.3 to 1.8 times as many sightings as with it, 61 to 64 % of them unlabelled, and lose 0.070 to 0.104 mAP (0.042 to 0.062 under metric A).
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

- **Linking agrees with the pre-registered photo-search metric.** The same four combinations lead (0.902 to 0.919), the ByteTrack and FastTrack combinations follow (0.877 to 0.885), and RT-DETRv2-R50 without NMS falls behind (0.776 to 0.799) except with TrackTrack. Like that metric, linking scores only the sightings that exist and does not count missed GT tracklets.
- **The order within the leading four differs from photo search** (RT-DETRv2-R50 + TrackTrack first, the two YOLO26x combinations last). The intervals overlap widely, and the query sets differ, so this order is not evidence for either detector.

---

## 7. Sensitivity to the crop setting

![Figure 4](results/figures/fig4_crop_sensitivity.png)

*Figure 4. Pre-registered photo-search mAP of the 9 primary combinations with three crop settings, all area-weighted and computed from the same cached candidate embeddings. Solid lines: NMS at IoU 0.40; dashed line: the baseline.*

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
- **Against 10 evenly spaced crops, the gain depends on the tracker.** It is significant for the five ByteTrack and FastTrack combinations (+0.010 to +0.014; the lower bound for RT-DETRv2-R50 + FastTrack is 0.0006) and not for the four BoT-SORT and TrackTrack combinations (−0.004 to +0.007). Selecting the largest boxes partly compensates for the distorted boxes of the first two trackers; with well-aligned boxes, 10 evenly spaced crops are about as good.

---

## 8. GT reference

| Gallery | Photo-search mAP | 95 % interval | Rank-1 | Recall@5 | Linking mAP |
|---|---:|---|---:|---:|---:|
| GT tracklets, 10 largest crops, area-weighted (reference) | 0.945 | 0.928–0.961 | 0.940 | 0.998 | 0.948 |
| GT tracklets, 5 evenly spaced crops | 0.934 | 0.916–0.951 | 0.931 | 0.998 |  |
| GT tracklets, 10 evenly spaced crops | 0.940 | 0.922–0.957 | 0.940 | 0.998 |  |
| YOLO26x + BoT-SORT, NMS 0.40 (rule's choice) | 0.912 | 0.889–0.932 | 0.898 | 0.989 | 0.902 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.892 | 0.869–0.913 | 0.873 | 0.984 | 0.877 |

The reference gallery is built from the 450 GT tracklets with the crop settings, embedder, selection and aggregation of the indexes (`vehicle_search`'s crop and embedding code applied to the GT boxes); the queries are the same 450 crops. Every query has a correct sighting in the reference gallery, and each GT tracklet is one gallery entry, so all metrics of Section 2.5 coincide for the reference.

**How large is the gap, and where does it come from?** Under the pre-registered metric the rule's choice is 0.034 below the reference (interval −0.050 to −0.018) and the baseline 0.053 (interval −0.071 to −0.037). These figures compare two different relevant sets: the reference retrieves all 450 GT tracklets, while the pre-registered AP of an index counts only the GT tracklets it covers. Metric A uses the same relevant set for both, and splits the gap in two:

| Combination | Metric A | Restricted reference | Total gap | 95 % interval | Ranking loss | 95 % interval | Coverage loss | 95 % interval | GT tracklets covered |
|---|---:|---:|---:|---|---:|---|---:|---|---:|
| YOLO26x + BoT-SORT | 0.809 | 0.832 | −0.136* | −0.164 to −0.110 | −0.023* | −0.034 to −0.012 | −0.114* | −0.140 to −0.088 | 394 |
| RT-DETRv2-R50 + BoT-SORT | 0.802 | 0.826 | −0.144* | −0.175 to −0.115 | −0.024* | −0.035 to −0.015 | −0.119* | −0.151 to −0.093 | 391 |
| RT-DETRv2-R50 + TrackTrack | 0.798 | 0.820 | −0.147* | −0.181 to −0.118 | −0.022* | −0.033 to −0.011 | −0.125* | −0.157 to −0.099 | 388 |
| YOLO26x + ByteTrack, no extra NMS (baseline) | 0.789 | 0.823 | −0.156* | −0.185 to −0.130 | −0.034* | −0.045 to −0.024 | −0.122* | −0.150 to −0.097 | 390 |
| YOLO26x + TrackTrack | 0.789 | 0.812 | −0.157* | −0.188 to −0.128 | −0.024* | −0.035 to −0.013 | −0.133* | −0.164 to −0.106 | 385 |
| YOLO26x + ByteTrack | 0.787 | 0.821 | −0.159* | −0.189 to −0.131 | −0.034* | −0.047 to −0.023 | −0.124* | −0.153 to −0.098 | 389 |
| YOLO26x + FastTrack | 0.787 | 0.819 | −0.159* | −0.188 to −0.133 | −0.032* | −0.044 to −0.022 | −0.127* | −0.155 to −0.102 | 388 |
| RT-DETRv2-R50 + ByteTrack | 0.779 | 0.808 | −0.167* | −0.199 to −0.135 | −0.030* | −0.040 to −0.021 | −0.137* | −0.167 to −0.109 | 382 |
| RT-DETRv2-R50 + FastTrack | 0.771 | 0.803 | −0.174* | −0.208 to −0.143 | −0.031* | −0.043 to −0.021 | −0.143* | −0.173 to −0.114 | 379 |

Metric A of each index, of the reference restricted to the GT tracklets that index covers, and the paired differences: total gap = index − reference (0.945); ranking loss = index − restricted reference; coverage loss = restricted reference − reference. Ordered by metric A.

- **Detection and tracking cost the rule's choice 0.136 mAP under metric A** (interval −0.164 to −0.110), and the baseline 0.156.
- **Most of it is coverage.** For the rule's choice, 0.114 comes from the 56 GT tracklets it misses (36 of them shorter than the 10-frame minimum of the tracklet filter, 32 in camera c008), and 0.023 from ranking. The ranking loss is not only a matter of distractors, fragments and tracking errors: the queries and the reference gallery are both cut from the GT boxes, which are drawn with a margin (about twice the area of a tight box; `vehicle_search/README.md`, Section 2.7), whereas every index gallery is cut from the tighter boxes of a detector and tracker. The reference therefore shares the crop style of the queries and the indexes do not, and part of the ranking loss is this difference in crop style. The coverage loss ranges from 0.114 to 0.143 over the nine combinations, the ranking loss from 0.022 to 0.034.
- **The two parts separate the trackers differently.** The ranking loss is 0.022 to 0.024 for the four BoT-SORT and TrackTrack combinations and 0.030 to 0.034 for the five ByteTrack and FastTrack combinations (Section 4.1). The coverage loss is lowest for YOLO26x + BoT-SORT (0.114) and higher for YOLO26x + TrackTrack (0.133), which is why the two are tied under the pre-registered metric and not under A.
- **Agreement with the values of the retraining run.** The records of the run that produced this checkpoint give an S02 mAP of 0.943 on GT tracklets (`results/checkpoint_records.json`). Its protocol, that of `experiments/matching_postprocessing`, uses one crop as the query: of up to 10 evenly spaced GT crops per tracklet (longest side 320 px), the crop of the largest box is the query, and the area-weighted mean of all 10 crops is the gallery entry; the query's camera is excluded. Re-running exactly this protocol on crops cut by `vehicle_search` gives mAP 0.94301, Rank-1 0.93333 and Recall@5 0.99778, equal to the recorded values to five decimals. This confirms that the embedder is loaded and applied as in the run that produced the checkpoint.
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

Wall time in seconds for the 8,109 frames of S02, model loading included. Detection was computed once per detector (in the baseline build for YOLO26x and in the RT-DETRv2-R50 + ByteTrack build) and is added to every combination of that detector. Every other stage of every combination was computed in full in its recorded build (`stages_computed` in `results/eval.json`).

| Detector | Detection stage | Frames/s over the stage | c006 (includes model loading) | c007 | c008 | c009 | GPU during detection: median SM clock / highest temperature |
|---|---:|---:|---:|---:|---:|---:|---|
| YOLO26x | 112.7 s | 72.0 | 58.9 | 75.9 | 75.2 | 83.4 | 1,320 MHz / 84.8 °C |
| RT-DETRv2-R50 | 217.0 s | 37.4 | 49.3 | 28.4 | 29.6 | 52.6 | 1,282 MHz / 84.3 °C |

Frames per second include video decoding; per camera from the per-camera times in `results/builds.json`.

- **RT-DETRv2-R50 detection was partly measured while another process strained the machine.** While it processed c007 and c008, another process on the machine used most of the available RAM; on these two cameras it ran at 28.4 and 29.6 frames/s, against 49.3 (model loading included) and 52.6 frames/s on c006 and c009. This observation comes from a memory log of the machine that is not part of the repository. Over the whole stage, RT-DETRv2-R50 took 1.9 times as long as YOLO26x (217.0 against 112.7 s); on c009, which neither measurement had disturbed, it took 1.6 times as long per frame (52.6 against 83.4 frames/s).
- **The GPU ran hot.** During detection and embedding the median SM clock was 1.25 to 1.47 GHz, with highest temperatures of 83 to 88 °C (`results/builds.json`), below the clocks of a cool GPU. `vehicle_search/README.md` (Section 6.2) measured 88 frames/s for YOLO26x on S05 on the same machine; the absolute speeds here are therefore lower than the hardware allows, while both detectors ran at similar clocks (1,320 and 1,282 MHz).
- **After detection, embedding dominates.** The fine-tuned SigLIP2-B 384 embeds 129 to 166 candidate crops per second (JPEG decoding included), so the embedding time follows the number of candidate crops: TrackTrack, with the fewest sightings, is the fastest to embed with either detector, and RT-DETRv2-R50 without NMS and with ByteTrack, BoT-SORT or FastTrack (26,646 to 33,277 candidate crops) the slowest (182.0 to 226.5 s). Tracking takes 5 to 18 s and is not a cost factor.
- **The rule's choice costs no more than the baseline** (242 s against 249 s). An RT-DETRv2-R50 index takes 333 to 393 s.
- One secondary build (YOLO26x + BoT-SORT without NMS) was interrupted during its embedding stage. Its partial stage caches were deleted and it was rebuilt from the cached detections, so its record in `results/builds.json` covers complete runs of all stages after detection.

---

## 10. Conclusions

1. **The selection rule chose YOLO26x + BoT-SORT with class-agnostic NMS at IoU 0.40.** It is the combination to evaluate on S05. It has the highest mAP under the pre-registered metric and under every supplementary metric, and costs no more to build than the baseline.
2. **Its advantage over the baseline is +0.020 and significant under the pre-registered metric and under metrics A and B, but not under the variant B′** (+0.014, interval −0.005 to +0.035), under which the rule would keep the baseline. The choice is therefore supported, but its margin over the baseline depends on how fragments and missed GT tracklets are traded off, and S02 cannot settle that trade-off.
3. **The tracker matters more than the detector.** With the same tracker, YOLO26x and RT-DETRv2-R50 differ by at most 0.004 under the pre-registered metric and by at most 0.015 under metric A, in either direction, and RT-DETRv2-R50, the best detector by single-camera IDF1 in `experiments/detector_comparison`, takes 1.6 to 1.9 times as long to detect: the detector ranking by IDF1 does not carry over to search accuracy.
4. **Two properties of the tracker matter: the box from which the crops are cut, and coverage.** The ranking of existing sightings is better with BoT-SORT and TrackTrack, whose boxes follow the detections closely; ByteTrack and FastTrack distort the box shape. Coverage is best with BoT-SORT and worst with TrackTrack among the YOLO26x combinations. Only BoT-SORT is good at both, which is why it leads under every metric while TrackTrack keeps up with it only under the pre-registered one. The box explanation comes from a diagnostic defined after the results and was not tested directly.
5. **The pre-registered metric hides coverage.** Because it normalises by the correct sightings that exist, it ranks YOLO26x + TrackTrack level with YOLO26x + BoT-SORT although TrackTrack misses 9 more GT tracklets; metrics A and B separate them (−0.020, significant). Future comparisons of indexes should report a coverage-aware metric next to it.
6. **The extra NMS is harmless with YOLO26x and necessary with RT-DETRv2-R50.** Without it, RT-DETRv2-R50 fills the index with parallel tracks of the same vehicles and loses 0.07 to 0.10 mAP with three of the four trackers.
7. **The 10 largest crops beat 5 evenly spaced crops for every combination** (+0.017 to +0.029, all significant), confirming the setting of `experiments/crop_selection` on detected tracklets of other trackers and another detector. Against 10 evenly spaced crops the 10 largest are significantly better only with ByteTrack and FastTrack (+0.010 to +0.014); with BoT-SORT and TrackTrack the difference is not significant (−0.004 to +0.007) and is negative for RT-DETRv2-R50 + BoT-SORT.

---

## 11. Limitations

- **The Re-ID checkpoint was selected on S02.** Absolute S02 accuracy is therefore optimistic, for every combination and for the GT reference alike. The comparison between combinations uses the same embedder and the same queries, so this bias is shared, but S02 numbers should not be read as the expected accuracy on new footage; S05 is reserved for that.
- **The pre-registered metric does not penalise partly missed vehicles.** It normalises the AP of a query by the correct sightings present in the index, so a GT tracklet missed in one of several cameras costs nothing; only a vehicle without any correct sighting scores zero. The supplementary metrics that count such misses (Section 3.3) were defined after the first results, and one of them (B′) reverses the comparison with the baseline.
- **The order of rule and results cannot be verified from the repository.** The rule was written before any search result was computed, but the experiment was committed in one step after the analysis. `results/eval_first_run.json` shows the first run's output, not when the rule was written.
- **S02 is small.** It has 4 cameras and 145 vehicles, so the bootstrap over vehicles gives wide intervals, and differences of about one percentage point of mAP cannot be separated. "Not significantly below the best" means "not distinguishable on S02", not "equal".
- **Some significance marks are borderline.** Differences with an interval bound within 0.001 of zero (`near_zero` in `results/eval.json`) are not robust to the resampling; a different random seed could change their mark. In the tables of this report these are YOLO26x + FastTrack − baseline (+0.005, lower bound −0.0007) and the same without NMS (+0.006*, lower bound 0.00003), RT-DETRv2-R50 + FastTrack 10 largest − 10 evenly spaced (+0.010*, lower bound 0.0006), and, under B′, YOLO26x + FastTrack − baseline (−0.009*, upper bound −0.0002) and RT-DETRv2-R50 + ByteTrack − baseline (−0.017, upper bound +0.001), and the metric A difference of YOLO26x + TrackTrack without NMS to the same with NMS (+0.001, lower bound −0.0006).
- **The trackers run on cached boxes.** No motion compensation is applied (the cameras are static), no appearance features are used, and TrackTrack runs without its step that recovers boxes suppressed by the detector's NMS, which needs the raw detector outputs. TrackTrack and BoT-SORT are therefore evaluated in a reduced form.
- **All trackers use their ultralytics default parameters.** These differ between trackers: TrackTrack ignores detections with a score of 0.25 or less and starts a track only from a detection scoring above 0.7, whereas ByteTrack, BoT-SORT and FastTrack use every detection above 0.1 (the detector threshold) and start tracks from 0.25. No tracker parameter was tuned for these detectors or for S02.
- **The photo query is a GT crop from the same videos.** It is the largest GT box of a tracklet, cut from the footage that the index is built from. A user's photo differs in resolution, angle and lighting, and is not taken at the same moment as a sighting in the index.
- **Queries and index galleries differ in crop style.** The query crops come from the GT boxes, which are drawn with a margin (about twice the area of a tight box), while the sightings of every index come from detector or tracker boxes; the GT reference gallery shares the queries' style. All combinations are compared on the same queries, but the mismatch is part of the ranking loss of Section 8 and may interact with the box-shape differences of Section 4.1. Queries cut from shrunk GT boxes were not tested.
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
| `common.py` | The 16 combinations, the build configuration of each, labels, paths |
| `build_indexes.py` | Builds the S02 index of one combination with `vehicle_search` and records the wall time per stage and the GPU state in `results/builds.json`; a stage read from the cache never replaces a recorded time |
| `queries.py` | Photo-search query crops, GT reference crops and the crops of the `experiments/matching_postprocessing` protocol, embedded with the fine-tuned embedder |
| `evaluate.py` | Photo search (pre-registered and supplementary metrics), linking, index metrics and diagnostics, bootstrap intervals, the selection rule, crop sensitivity, the GT reference and its gap decomposition, the check against the retraining run's values and against the first run |
| `report_tables.py` | Generates every table of this report from the result files; `--check` verifies that each appears verbatim here |
| `plot_results.py` | Figures |
| `results/eval.json` | All aggregate results: per combination photo search (pre-registered and supplementary metrics) and linking with intervals and paired differences (with `significant` and `near_zero` flags), index metrics, timing, crop sensitivity, GT reference, the selection rule and its outcome under each metric, `first_run_check` |
| `results/eval_first_run.json` | Unchanged output of the first evaluation run (before the diagnostics and supplementary metrics were added) |
| `results/per_query_ap.json` | Per-query AP of every combination under the pre-registered and supplementary metrics, of every crop setting and of the GT reference |
| `results/builds.json` | Build record of every index: wall time per stage and per camera, GPU state, counts, cache keys, model provenance, tracker parameters |
| `results/queries.json` | Query and reference crop counts, query crop sizes, embedder settings and embedding throughput |
| `results/checkpoint_records.json` | Values copied from the records of the run that produced the checkpoint: SHA-256, training settings, GT-tracklet evaluation on S02 and S05 |
| `results/figures/` | Figure 1 (`fig1_photo_search.png`), Figure 2 (`fig2_index_metrics.png`), Figure 3 (`fig3_box_shape.png`), Figure 4 (`fig4_crop_sensitivity.png`), Figure 5 (`fig5_metrics.png`) |

The indexes, the stage caches and the query embeddings are build outputs under `cache/` and are not committed.
