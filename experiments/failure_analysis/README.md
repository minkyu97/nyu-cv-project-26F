# Failure analysis of photo search on S05

The final photo-search system (detector, tracker, tracklet filter, crops, fine-tuned Re-ID model, cross-camera DBA matching, the "Not found" threshold of the demo and the linking of suggested timelines) is fixed by the earlier experiments. This experiment describes where and why it fails on the held-out scenario S05: how many returned sightings are correct and how many are wrong, at which stage of the pipeline each query fails first, which properties of the query and of the sightings go with a wrong first result, and, for a labelled random sample of wrong first results, what kind of error each is. Nothing is selected, tuned or changed, so there is no selection rule.

| Question | Section |
|---|---|
| How many returned sightings are correct, wrong or unlabelled? | 3.2 |
| At which stage does each query fail first: coverage, ranking or the "Not found" threshold? | 3.3 |
| Why does the index miss GT tracklets? | 3.4 |
| How much mAP do coverage and ranking cost against a gallery of GT tracklets? | 3.5 |
| Which properties of the query and of the sightings go with a wrong first result? | 4 |
| What kind of error is a wrong first result, in a labelled random sample? | 5 |
| How far do the labels of a person and of the AI model agree on this sample? | 6 |
| How do suggested timelines fail? | 7 |

The protocol of Section 2, the label sheet (`labels.py`) and the sampling code (`sample.py`) were committed before any case of the sample was drawn or looked at and before any result of Part 1 was computed; the repository history shows this order. Only two counts were taken while the label sheet was designed: the number of Top-1 errors (433) and how many of them rank an unlabelled sighting first (202). Section 2 is unchanged since, apart from two paragraphs of Section 2.5 (the note on the precedence and the labelling conventions), which were committed after the case images were generated and before the first case was labelled, and the wording on the cross-check in Sections 2.5 and 2.6 (last sentence of "Labelling"; heading, first line and description of the sheet in Section 2.6), which was updated when the cross-check was done; `labels.py` later received the text of the definitions for the cross-check page. Analyses added after the first results are marked as such (Sections 3.4 and 3.5).

---

## 1. Summary

All results are on S05 (19 cameras, 337 vehicles, 2,448 sightings, 1,779 photo-search queries, of which 1,776 have a correct sighting in another camera), with the final index as it is used by the demo. Intervals are 95 %: from a bootstrap over the vehicles for the automatic analysis, Wilson intervals for the labelled sample. "Registered protocol" is the query protocol of `experiments/matching_threshold`; "own camera removed" is the variant without the near-duplicate of the query (Section 2.3).

| Quantity (S05) | Value |
|---|---:|
| Top-1 errors (registered / own camera removed) | 433 / 468 of 1,776 present queries |
| Correct first result at 0.74 (registered / own camera removed) | 72.8 % / 66.7 % |
| Returned sightings at 0.74: correct / another GT vehicle / unlabelled | 7,676 / 4,981 / 1,620 |
| Metric A: index / GT-tracklet ceiling; ranking loss / coverage loss | 0.639 / 0.748; −0.048* / −0.061* |
| Uncovered GT tracklets that the label rule cannot or does not label although a raw track follows the vehicle | 78 of 154 |
| Labelled sample (labels of the cross-check by a person): primary cause viewpoint change / truncated, small or blurred crop / look-alike | 21 (35.0 %) / 17 (28.3 %) / 11 (18.3 %) |

| Question | Result |
|---|---|
| Returned sightings (Section 3.2) | At the threshold 0.74 the 1,776 present queries return 14,277 sightings: 7,676 correct (53.8 %), 4,981 of another GT vehicle (34.9 %) and 1,620 without a GT label (11.3 %). 55.7 % of the queries return at least one sighting of another vehicle, and the result lists hold 70.1 % of the correct sightings. At 0.78 the precision rises to 62.7 % and the recall falls to 57.3 %. |
| Stage that fails first (Section 3.3) | Ranking: 433 of the 1,779 queries (24.3 %) have a correct sighting in another camera but not at the first rank, against 50 (2.8 %) whose correct first result scores below 0.74 and 3 (0.2 %) without any correct sighting. Without the near-duplicate the ranking failures rise to 468 and the "Not found" failures to 123. A user sees a wrong first result for 19.2 % of the present queries and "Not found" for 8.0 %; 52.3 % of the absent queries are reported found. |
| Coverage (Section 3.4) | The index misses 154 of the 1,779 GT tracklets. For 78 of them the vehicle is not lost by the pipeline: 17 GT tracklets have fewer GT boxes than the minimum of the GT label rule, and 61 are followed over at least 90 % of their GT boxes by one track that the label rule rejects because the GT annotation covers only part of the track's frames. 50 are removed by the tracklet filter as shorter than 10 frames (median 5 GT boxes). |
| mAP decomposition (Section 3.5) | Metric A is 0.639 against 0.748 for a gallery of GT tracklets with the same crops, embedder and matching: a gap of −0.109, of which −0.048 is ranking and −0.061 coverage. The GT-tracklet gallery itself reaches a Rank-1 of only 0.821. With relaxed GT labels (a diagnostic) the gap shrinks to −0.064 and Rank-1 rises by 0.037. |
| Attributes (Section 4) | The Top-1 error rate falls with the number of correct sightings available (58.7 % with one, 7.4 % with eight or more) and with the size of the query box (78.4 % below 200 px, 18.3 % at 400 px and above). Strong overlap of the query with another GT box (57.1 %, 14 queries) and a wrong candidate that overlaps the query's vehicle (38.6 % against 22.8 %) go with more errors; truncation at the frame border does not. A fifth of the errors (20.3 %) are decided by a score margin of at most 0.01. 46.7 % of the wrong first sightings carry no GT label. |
| Labelled sample (Section 5) | Primary causes of 60 random Top-1 errors (labels of the cross-check by a person): viewpoint change 35.0 % (24.2–47.6 %), truncated, small or blurred crop 28.3 % (18.5–40.8 %), look-alike 18.3 % (10.6–29.9 %), GT doubt 10.0 % (4.7–20.1 %), crop problem 6.7 % (2.6–15.9 %), other 1.7 % (0.3–8.9 %), heavy occlusion 0 % (0.0–6.0 %). Regardless of the precedence, the wrong vehicle has the type and colour of the query vehicle in 83.3 % (72.0–90.7 %) of the cases and looks like the same model in 48.3 % (36.2–60.7 %). |
| Cross-check (Section 6) | Done for all 60 cases. The person and the AI model agree on the primary cause in 63 % of the cases (52–75 %; Cohen's kappa 0.52, 0.35 to 0.66) and on the single fields in 77–100 %. Against the AI labels, truncated, small or blurred crops rise from 7 to 17 cases and GT doubt falls from 12 to 6; viewpoint change stays the most frequent cause. |
| Suggested timelines (Section 7) | They fail by chaining look-alike vehicles: the largest linked group of the S05 index holds 32 sightings of five Jeep Wranglers of three colours in 16 cameras. |

**Conclusions**
- **The system fails mainly at ranking, and the ranking errors are mostly look-alikes seen from another side.** At 0.74, coverage and threshold failures together (53 queries) are an eighth of the ranking failures (433). A gallery of GT tracklets with the same crops, model and matching misses Rank-1 for 17.9 % of the queries, against 24.5 % for the index, so the ranking errors are mostly a limit of the Re-ID model on S05; the rest comes from the index, among it the distractors that the GT does not annotate (the first result of 93 of the 433 Top-1 errors, 21.5 %, has no GT overlap, which cannot occur in a gallery of GT tracklets) and the crop style of the tracker boxes. In the labelled sample, the wrong vehicle has the query vehicle's type and colour in 83.3 % of the cases, and in two thirds of the cases the correct sighting shows the vehicle from another side than the query.
- **Heavy occlusion is not a typical failure on S05;** none of the 60 sampled errors has a heavily occluded crop, although partial occlusion by poles, signs and other vehicles is common (50.0 % of the cases).
- **A large part of the measured failure is the evaluation's.** The GT label rule leaves sightings that follow a GT vehicle unlabelled; 46.7 % of the wrong first sightings carry no label, a tenth of the sampled errors (10.0 %, 4.7–20.1 %) show a vehicle that cannot be told from the query vehicle in any comparable detail, and relaxing the label rule removes 64 of the 433 Top-1 errors. The S05 accuracy of the earlier experiments is therefore a conservative estimate, by an amount the GT cannot settle.
- **The threshold mostly decides between a wrong result and "Not found", not between a correct one and "Not found".** At 0.74 a present query is rarely reported "Not found" (8.0 %, 15.3 % without the near-duplicate); of the 142 present queries reported "Not found", 92 would otherwise have shown a wrong first result and 50 a correct one. A fifth of the present queries see a wrong first result, and half of the absent queries are reported found.

---

## 2. Setup and protocol

### 2.1 Hardware and software
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB (re-creation of the query embeddings and the reference gallery only) |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 47 GB available to WSL2 (Linux 6.18) |
| Environment | uv project in this directory, depending on `vehicle_search` (editable), with the library versions of `experiments/matching_threshold` (same `uv.lock` apart from the project name) |

### 2.2 The system under analysis
| Part | Setting | Chosen by |
|---|---|---|
| Detector | YOLO26x, score > 0.1, class-agnostic NMS at IoU 0.40 | `experiments/detector_comparison`, `experiments/detector_tracker_search` |
| Tracker | BoT-SORT | `experiments/detector_tracker_search` |
| Tracklet filter | at least 10 frames, at least 50 % of the bottom-centre points inside the ROI, movement of the box centre at least 0.75 × the median box height | defaults of `vehicle_search` |
| Crops and aggregation | 30 candidate crops per tracklet (5 % margin, longest side 512 px); the 10 largest, area-weighted mean | `experiments/crop_selection` |
| Re-ID model | fine-tuned SigLIP2-B 384 (SHA-256 `484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8`) | `experiments/matching_postprocessing` |
| Matching | cross-camera DBA, k = 3, alpha = 3 | `experiments/matching_threshold` |
| Threshold | 0.74, the value of the demo index; the pre-registered 0.78 for reference | `experiments/matching_threshold`, Sections 6 and 7.5 |
| Linking | average linkage at 0.70, gap ≤ 60 s, group score `max` | `experiments/timeline_linking`, Sections 8 and 9 |

The S05 index has 19 cameras, 4,269 raw tracks, 2,448 tracklets (one sighting each), 1,681 sightings with a GT label and 810 linked groups; it covers 1,625 of the 1,779 GT tracklets (`experiments/matching_threshold`, Section 7.1). The analysis reads the index, its GT labels and the stage caches it was built from (detections, raw tracks and tracklets, with the cache keys of its manifest), and changes none of them. No detection, tracking or index stage is recomputed.

### 2.3 Queries, scoring and thresholds
The registered photo-search protocol of `experiments/matching_threshold` (its Sections 2.3, 2.6 and 7.3), unchanged:

| Item | Setting |
|---|---|
| Queries | The 1,779 GT query crops of S05, one per GT tracklet: the crop of its largest GT box (5 % margin, longest side 512 px), embedded with the fine-tuned embedder. The embeddings are those of the S05 evaluation of `experiments/matching_threshold`; `reference.py` re-creates all of them with the same code and compares them (Section 3.1) |
| Scores | `vehicle_search.search.score()` with the matching method of the index manifest (cross-camera DBA): the scoring of the demo |
| Ranking | All sightings of the other cameras by decreasing score, equal scores in index order; the sightings of the query's camera are left out at ranking time |
| Correct sighting | A sighting whose GT label is the query's vehicle |
| Present / missing | Present: the query's vehicle has a correct sighting in another camera (1,776 queries); missing: it has none (3) |
| Absent | Leave-vehicle-out: for each present query, every sighting labelled with its vehicle is removed, the offline part of cross-camera DBA is recomputed on the reduced gallery, and the query is scored again; unlabelled sightings stay |
| Found / "Not found" | Found when the best score over the other cameras reaches the threshold |
| Thresholds | 0.74, the threshold of the index (main); 0.78, the pre-registered threshold, for reference |

**Near-duplicate of the query.** Each query crop is cut from the videos of the index, so the sighting of its own GT tracklet is a near-duplicate of it in its own camera. That sighting is never ranked, but cross-camera DBA mixes it into the other-camera sightings of the query's vehicle and raises their scores; on S05 this raises the AUROC of the found / not-found decision by 0.070 and Rank-1 from 0.735 to 0.755 (`experiments/matching_threshold`, Section 7.4). A photo from outside the videos has no near-duplicate. Every number of Part 1 that depends on scores is therefore also given in the variant **own camera removed**: for a query from camera c, the gallery is the sightings of the other cameras only, and the offline part of cross-camera DBA is computed on that gallery (in the absent condition also without the query's vehicle). Coverage (Section 3.4) does not depend on scores. The sample of Part 2 is drawn under the registered protocol.

### 2.4 Part 1: error decomposition (all queries, automatic)

**Returned sightings.** At a threshold t, the result list of a query holds the sightings of the other cameras with a score at or above t. Each returned sighting is *correct* (the query's vehicle), *wrong* (another GT vehicle) or *unlabelled* (GT label −1). Reported as totals over the queries and per query (mean, median, share of queries with at least one wrong or unlabelled sighting), for present, missing and absent queries.

**What an unlabelled sighting shows.** The GT label rule (`vehicle_search/README.md`, Section 2.7) gives a tracklet a GT id only when that id wins the per-frame matching between tracklet boxes and GT boxes (Hungarian, IoU ≥ 0.3) in at least max(3, 50 %) of the tracklet's frames inside the id's annotated span; otherwise −1. For every unlabelled sighting the votes of this matching are recomputed, and its *most-voted GT id* (the id with the most votes, ignoring the 50 % condition) puts it into one of three groups: it overlaps the query's vehicle (most-voted id = the query's vehicle: a fragment or a mixed tracklet of that vehicle that failed the rule), it overlaps another GT vehicle, or it has no vote (a vehicle that the GT does not annotate because only one camera sees it, or a false or static detection).

**Stage that fails first.** Each query is assigned to exactly one class, in the order of the pipeline:

| Class | Condition |
|---|---|
| Coverage | no correct sighting in another camera (missing) |
| Ranking, first correct at rank 2–5 | the first correct sighting ranks second to fifth |
| Ranking, first correct below rank 5 | the first correct sighting ranks sixth or lower |
| Threshold ("Not found") | the first-ranked sighting is correct but scores below t |
| Correct | the first-ranked sighting is correct and scores at or above t |

Reported at t = 0.74 and t = 0.78, in the registered protocol and with the own camera removed. For the two ranking classes, the first-ranked sighting is described further: another GT vehicle or unlabelled (with the three groups above), and at or above t (the user sees a wrong first result) or below it (the user sees "Not found"). The same queries are also counted by the **outcome the user sees** at t: present queries with a correct first result, a wrong first result (the first result is not correct and scores at or above t), or "Not found"; absent queries found falsely (best score at or above t), with the kind of their first result (another GT vehicle; unlabelled, overlapping the removed vehicle, another vehicle or none); missing queries found or not.

**Why the index misses GT tracklets (coverage).** A GT tracklet (the GT boxes of one vehicle in one camera) is covered when a sighting of its camera carries its vehicle's GT label. Each uncovered GT tracklet is assigned to the first stage that loses it, using the stage caches of the index:

| Cause | Condition (the first that applies) |
|---|---|
| Not detected | fewer than 3 of its GT boxes are matched by a detection: per-frame Hungarian matching with IoU ≥ 0.3 between the detections that enter the tracker (after the NMS) and the GT boxes of the frame; 3 is the minimum number of votes of the label rule |
| Detected, not tracked | at least 3 GT boxes are matched by a detection, but no raw track (tracker output before the filter) is matched to the vehicle in any frame by the label rule's matching between raw tracks and GT boxes |
| Merged with another vehicle | raw tracks are matched to the vehicle, but the label rule applied to all raw tracks of the camera gives none of them its label, and the raw track with the most matches to the vehicle takes another vehicle's label |
| Fragmented | as before, but the raw track with the most matches to the vehicle takes no label (fewer than max(3, 50 %) of its frames inside the vehicle's span) |
| Removed by the tracklet filter | a raw track takes the vehicle's label, but every such track is removed by the filter; the reason is the set of filter rules that the longest of them fails (too short, ROI share, too little movement) |
| Label lost after the filter | a raw track that takes the vehicle's label is kept by the filter, but in the index no sighting of the camera carries the label (the per-frame matching changes once the removed tracks are gone) |

Reported for every uncovered GT tracklet, with its length in frames, and separately for the vehicles of the missing queries.

**mAP decomposition: ceiling, ranking and coverage.** As `experiments/detector_tracker_search` (Section 8) did on S02, now on S05 with the final scoring. The reference gallery holds one entry per GT tracklet (1,779), computed from its GT boxes with the crop settings, embedder, selection and aggregation of the index: up to 30 evenly spaced candidate crops, the 10 largest, area-weighted mean (`reference.py`). Metric A of `experiments/detector_tracker_search` (Section 2.5: a GT tracklet is retrieved at the rank of its first correct sighting, and the AP is divided by the number of the vehicle's GT tracklets in the other cameras) is computed for the index, for the reference, and for the reference restricted to the GT tracklets that the index covers. Total gap = A(index) − A(reference); ranking loss = A(index) − A(restricted reference); coverage loss = A(restricted reference) − A(reference). Cross-camera DBA is computed on each gallery separately. Reported in the registered protocol, with the own camera removed, and with cosine similarity, which has no near-duplicate effect. In the registered protocol the reference gallery holds the query's own GT tracklet, an even closer near-duplicate than the sighting in the index, so the ranking loss is overstated there; the variant with the own camera removed has no such effect. The pre-registered photo-search mAP, Rank-1 and Recall@5 of each gallery are given beside.

**Attributes.** For every present query: Q is the query's GT box (in the frame of its largest GT box), C the best-ranked correct sighting and W the best-ranked sighting that is not correct (another GT vehicle or unlabelled). The query is a **Top-1 error** when W ranks above C. The attributes:

| Attribute | Of | Definition | Bins |
|---|---|---|---|
| Occlusion | Q | share of the box area covered by the union of the other GT boxes of the same frame | 0; above 0 to 0.1; above 0.1 to 0.3; above 0.3 |
| Occlusion | C, W | mean over the sighting's 10 embedding frames of the share of its box covered by the union of the GT boxes of that frame, without the GT box that overlaps it most when their IoU is at least 0.3 | as for Q |
| Size | Q | longest side of the box in pixels | below 100; 100–199; 200–399; 400 and above |
| Size | C, W | median longest side of the box over the embedding frames | as for Q |
| Truncation | Q | the box lies within 2 px of the frame border | yes / no |
| Truncation | C, W | the box lies within 2 px of the frame border in at least half of the embedding frames | yes / no |
| Camera pair | Q → C, Q → W | the query's camera and the camera of C (of W) | per camera |
| Score margin | W, C | score of W − score of C (positive for a Top-1 error) | up to 0.01; 0.01–0.03; 0.03–0.10; above 0.10 |
| Correct sightings available | | number of correct sightings in the other cameras | 1; 2–3; 4–7; 8 and above |
| W overlaps the query's vehicle | W | W has at least one vote of the label rule's matching for the query's vehicle | yes / no |

Reported: the Top-1 error rate per bin with its interval, and the distribution of each attribute in Top-1 errors and in correct Top-1 results. The GT boxes are drawn with a margin (about twice the area of a tight box), and the GT annotates only vehicles seen by two or more cameras, so the occlusion measure overstates the overlap between annotated vehicles and misses occluders that the GT does not annotate (vehicles seen by one camera, poles, trees).

**Uncertainty.** 1,000 bootstrap resamples of the 337 S05 vehicles (numpy `default_rng(0)`, multinomial counts: the resamples of the S05 evaluation of `experiments/matching_threshold`); each query is weighted by the number of draws of its vehicle; 95 % percentile intervals.

### 2.5 Part 2: labelled sample of Top-1 errors

**Population and sample.** The Top-1 errors of the registered protocol: present queries whose first-ranked sighting is not correct (another GT vehicle or unlabelled), regardless of the threshold. A simple random sample of 60 of them without replacement (all of them if there were fewer): numpy `default_rng(20261203).choice` over the population in query order; the cases are numbered C01 to C60 in the order of the draw (`sample.py`).

**Case image.** One image per case (`case_images.py`, `results/cases/<case id>.jpg`, JPEG of at most about 100 KB), with the camera, the sighting id, the GT label and the score written beside each part:
- A, the query: its crop, and its full frame with the GT box drawn;
- B, the wrong top-1 sighting: its thumbnail (the crop of its largest box), 4 of its embedding crops evenly spaced over its embedding frames, and the full frame of its largest box with the box drawn;
- C, the best-ranked correct sighting: its thumbnail, 4 of its embedding crops evenly spaced, and its rank.

**Label sheet** (`labels.py`). A = the query vehicle, B = the vehicle of the wrong top-1 sighting, C = the best-ranked correct sighting.

| Field | Values | Definition |
|---|---|---|
| Type of A, of B | sedan, SUV, pickup, van, truck, bus, other, unclear | sedan includes hatchbacks, coupés and estates; SUV includes crossovers; van includes minivans; truck: box, delivery and other commercial trucks |
| Colour of A, of B | white, black, silver/grey, red, blue, other, unclear | the main body colour |
| Similarity of A and B | 1, 2, 3, unclear | 1: same type and colour and the same model as far as visible; 2: same type and colour; 3: type or colour differ; unclear: they cannot be compared |
| Occlusion of the query, wrong and correct crops | none, partial, heavy | partial: less than about half of the vehicle hidden by another object; heavy: about half or more hidden |
| Truncated (each crop) | yes, no | about a quarter or more of the vehicle cut off by the image border |
| Too small or blurred (each crop) | yes, no | details such as lights, grille or badges cannot be made out |
| View (each crop) | front, rear, side, unclear | front: the front is visible, including oblique front views; rear likewise; side: neither front nor rear is clearly visible |
| Crop problem | none, other vehicle, merged | other vehicle: another vehicle dominates one of the three crops; merged: the crops of one sighting show two different vehicles (the tracker merged them) |
| GT doubt | yes, no | A and B look like the same vehicle although B carries another GT id or no GT label |
| Note | free text | |

Derived by `labels.py`, not labelled: *same side* (the views of the query and of C are equal; unclear if either is unclear) and the primary cause.

The sheet extends a minimal sheet (type, colour, similarity, state of the query and wrong crops, same side of query and correct sighting, crop problem, GT doubt) in four ways, decided before any case was looked at: "unclear" is a value of type, colour, similarity and view, because small or occluded crops do not always show them; the state and the view are also labelled for the best correct sighting, whose poor crop can be the reason it loses; same side is derived from three labelled views instead of being judged directly; GT doubt also covers an unlabelled B, because 202 of the 433 Top-1 errors rank an unlabelled sighting first, and such a sighting may be the query's vehicle itself.

**Primary cause.** The first of the following that applies (`labels.primary_cause`):

| Precedence | Primary cause | Condition |
|---:|---|---|
| 1 | GT doubt | GT doubt = yes |
| 2 | Crop problem | crop problem is other vehicle or merged |
| 3 | Heavy occlusion | the query, wrong or best correct crop is heavily occluded |
| 4 | Truncated, small or blurred crop | one of the three crops is truncated, or too small or blurred |
| 5 | Viewpoint change | the query and the best correct sighting show different sides (both known) |
| 6 | Look-alike | similarity 1 or 2: B has the type and colour of A |
| 7 | Other | none of the above |

The precedence extends a minimal one (GT doubt > crop problem > heavy occlusion > viewpoint change > look-alike > other) by the cause "truncated, small or blurred crop" after heavy occlusion, so that every state field of the sheet can enter the primary cause.

**Conventions** (written after the case images were generated and before the first case was labelled; they make the definitions above operational and change none of them):
- A sighting (B, C) is judged from its thumbnail and its 4 embedding crops together, and its state (occlusion, truncation) is the state of most of these crops; the query is judged from its crop, with its full frame for context.
- Too small or blurred: in the largest crop shown, lights, grille or badges cannot be made out.
- View: the side that dominates the main crop (query crop or thumbnail); an oblique view counts as front or rear when the front or rear is visible.
- Similarity 1 needs a matching body shape (roofline, lights, grille or tailgate) beyond type and colour; 2 is same type and colour with a different or unverifiable shape.
- GT doubt = yes when A and B show the same model and colour, the crops allow comparing details beyond the body shape (wheels, lights, accessories, markings, damage), and none of them differs. When the views or the resolution do not allow such a comparison, GT doubt is no and the similarity records the resemblance.
- Crop problem "other vehicle": another vehicle covers a larger part of the main crop than the vehicle of interest; "merged": at least one of the shown crops of B or C shows a different vehicle than the others.

**Labelling.** Each case is labelled from its image alone, in case id order, and the labels are written to `results/labels_agent.csv` with a short note. The summary of the labels is computed only after all 60 cases are labelled; no label is changed afterwards. The sample labels were assigned by an AI model, not by a person; a person checked the sample in the cross-check of Section 6.

**Statistics.** The share of each primary cause and of each value of each field among the labelled cases, with 95 % Wilson intervals. The intervals treat the cases as independent draws; they ignore the finite-population correction (60 of 433 cases) and the dependence between queries of the same vehicle. Representative cases for the report figure: for each primary cause, the first three cases in case id order (no selection by eye).

### 2.6 Cross-check by a person

The material as it was prepared before the check; the check covered all 60 cases (Section 6).

- **Order:** `results/crosscheck_order.csv` lists the 60 cases in a random order (numpy `default_rng(4711).permutation`), so that the first n cases are a simple random subset for any n.
- **Sheet and page:** `results/labels_human.csv` has the columns of `results/labels_agent.csv`, with the identification columns filled, in the order of the cross-check. `crosscheck.html` (generated by `crosscheck_page.py`, self-contained, no network) shows the cases in that order with their images and without the sample labels, lets the person fill the fields, keeps the entries in the browser, and exports the sheet as CSV.
- **Agreement:** `agreement.py` reads both sheets, uses only the cases that the person labelled, and reports per field the percent agreement and Cohen's kappa with a bootstrap interval over the cases, and the confusion table of the primary cause. It works for any number of labelled cases and refuses case ids that do not match.

---

## 3. Error decomposition

### 3.1 Queries and reproduction

| Check | Result |
|---|---:|
| Query crops and embeddings re-created by `reference.py` and identical to those of the S05 evaluation | 1,779 of 1,779 |
| Largest difference of the best score per query to `experiments/matching_threshold` (its values are rounded to 6 decimals) | 5.0e-07 |
| AP (primary and metric A) and Rank-1 of every query equal to those of `experiments/matching_threshold` | yes |
| Largest difference of the leave-vehicle-out score per query | 5.2e-07 |
| GT labels of all 2,448 sightings reproduced by the label rule from the cached tracklets; tracklets reproduced by the filter from the cached raw tracks | yes |

`reference.py` cut all 1,779 query crops again from the GT boxes and embedded them with the code of `experiments/matching_threshold` (camera by camera, as its `queries.py`); crops and embeddings are bit-identical to those of the S05 evaluation. Scored through `vehicle_search.search.score()` on the final index, they reproduce the per-query results of that evaluation, and the stage caches reproduce the GT labels and the tracklets of the index. The reference gallery of Section 3.5 embedded 18,937 crops (the queries and the 10 largest of the 49,269 candidate crops of the GT tracklets); the crops took 285 s on the CPU and the embeddings 247 s on the GPU.

### 3.2 Returned sightings

| Setting | Threshold | Returned | Correct | Another GT vehicle | Unlabelled | Unlabelled: overlaps the query's vehicle / another vehicle / no GT | Precision | Precision among labelled | Recall | Returned per query: mean / median | Queries with a sighting of another GT vehicle | Queries with an unlabelled sighting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Registered protocol | 0.74 | 14,277 | 7,676 | 4,981 | 1,620 | 290 / 390 / 940 | 53.8 % | 60.6 % | 70.1 % | 8.04 / 6 | 990 (55.7 %; 51.4–60.1 %) | 882 (49.7 %; 44.6–54.1 %) |
| Registered protocol | 0.78 | 10,015 | 6,280 | 2,769 | 966 | 223 / 208 / 535 | 62.7 % | 69.4 % | 57.3 % | 5.64 / 4 | 743 (41.8 %; 37.5–46.4 %) | 641 (36.1 %; 31.5–40.1 %) |
| Own camera removed | 0.74 | 13,499 | 7,415 | 4,679 | 1,405 | 262 / 357 / 786 | 54.9 % | 61.3 % | 67.7 % | 7.60 / 6 | 891 (50.2 %; 45.6–54.6 %) | 788 (44.4 %; 39.1–49.1 %) |
| Own camera removed | 0.78 | 9,189 | 5,888 | 2,506 | 795 | 191 / 181 / 423 | 64.1 % | 70.1 % | 53.7 % | 5.17 / 4 | 619 (34.9 %; 30.2–39.3 %) | 534 (30.1 %; 25.5–34.2 %) |

Present queries (1,776); totals over the queries. Precision = correct ÷ returned; precision among labelled = correct ÷ (correct + another GT vehicle); recall = correct returned ÷ all correct sightings of the vehicle in the other cameras. Unlabelled sightings are split by their most-voted GT id (Section 2.4). Intervals: 95 %, vehicle bootstrap.

| Setting | Threshold | Absent queries found falsely | First result: another GT vehicle | Unlabelled, overlaps the removed vehicle | Unlabelled, overlaps another vehicle | Unlabelled, no GT overlap | Missing queries found |
|---|---:|---:|---:|---:|---:|---:|---:|
| Registered protocol | 0.74 | 929 (52.3 %; 47.6–57.1 %) | 555 | 130 | 60 | 184 | 2 of 3 |
| Registered protocol | 0.78 | 637 (35.9 %; 31.4–40.4 %) | 390 | 100 | 39 | 108 | 2 of 3 |
| Own camera removed | 0.74 | 882 (49.7 %; 44.7–54.4 %) | 535 | 124 | 52 | 171 | 2 of 3 |
| Own camera removed | 0.78 | 586 (33.0 %; 28.7–37.4 %) | 364 | 93 | 35 | 94 | 2 of 3 |

Absent: the 1,776 present queries with every sighting of their vehicle removed (leave-vehicle-out, Section 2.3); the first result is classified for the falsely found ones. Missing: the 3 queries without a correct sighting in another camera.

- **About half of the returned sightings are correct at 0.74** (53.8 %); a third show another GT vehicle and a ninth carry no GT label. At 0.78 the precision rises to 62.7 % and the recall falls from 70.1 % to 57.3 %. Without the near-duplicate the precision changes by at most 1.4 points and the recall by at most 3.6 points.
- **The unlabelled sightings are not all wrong.** 290 of the 1,620 unlabelled sightings returned at 0.74 overlap the query's vehicle by the votes of the label rule: they are fragments or long tracks of that vehicle that did not receive its label. 940 have no GT overlap at all; they show vehicles that the GT does not annotate (seen by one camera only) or false and static detections.
- **The absent condition is partly not absent.** Of the 929 absent queries found falsely at 0.74, 130 (14 %) have as first result an unlabelled sighting that overlaps the removed vehicle: leave-vehicle-out removes only the labelled sightings (`experiments/matching_threshold`, Section 9), so these queries still find their own vehicle.

### 3.3 Stage that fails first

![Figure 1](results/figures/fig1_stages.png)

*Figure 1. Left: the stage that fails first, as shares of all 1,779 queries, in the registered protocol and with the own camera removed, at the threshold of the index (0.74) and at the pre-registered threshold (0.78). Right: metric A of the index (dot), the ranking loss (blue, up to the restricted reference) and the coverage loss (grey, up to the reference of GT tracklets), Section 3.5.*

| Stage that fails first | Registered protocol, 0.74 | Registered protocol, 0.78 | Own camera removed, 0.74 | Own camera removed, 0.78 |
|---|---:|---:|---:|---:|
| Coverage: no correct sighting in another camera | 3 (0.2 %; 0.0–0.4 %) | 3 (0.2 %; 0.0–0.4 %) | 3 (0.2 %; 0.0–0.4 %) | 3 (0.2 %; 0.0–0.4 %) |
| Ranking: first correct at rank 2–5 | 288 (16.2 %; 14.3–18.3 %) | 288 (16.2 %; 14.3–18.3 %) | 312 (17.5 %; 15.3–20.0 %) | 312 (17.5 %; 15.3–20.0 %) |
| Ranking: first correct below rank 5 | 145 (8.2 %; 6.7–10.0 %) | 145 (8.2 %; 6.7–10.0 %) | 156 (8.8 %; 7.2–10.6 %) | 156 (8.8 %; 7.2–10.6 %) |
| Threshold: first result correct but below it ("Not found") | 50 (2.8 %; 2.0–3.7 %) | 110 (6.2 %; 4.9–7.6 %) | 123 (6.9 %; 5.5–8.5 %) | 238 (13.4 %; 11.4–15.9 %) |
| Correct first result at or above the threshold | 1,293 (72.7 %; 69.1–75.5 %) | 1,233 (69.3 %; 65.5–72.3 %) | 1,185 (66.6 %; 62.6–70.1 %) | 1,070 (60.1 %; 55.7–63.9 %) |

Counts of all 1,779 queries, with shares and 95 % intervals (vehicle bootstrap). The ranking and coverage classes do not depend on the threshold.

| First result of a ranking failure | Registered protocol, 0.74: at or above / below | Registered protocol, 0.78: at or above / below | Own camera removed, 0.74: at or above / below | Own camera removed, 0.78: at or above / below |
|---|---:|---:|---:|---:|
| another GT vehicle | 181 / 50 | 163 / 68 | 184 / 84 | 150 / 118 |
| unlabelled, overlaps the query's vehicle | 63 / 4 | 58 / 9 | 55 / 10 | 49 / 16 |
| unlabelled, overlaps another GT vehicle | 32 / 10 | 26 / 16 | 24 / 11 | 19 / 16 |
| unlabelled, no GT overlap | 65 / 28 | 53 / 40 | 57 / 43 | 37 / 63 |
| all | 341 / 92 | 300 / 133 | 320 / 148 | 255 / 213 |

The first-ranked sighting of the queries of the two ranking classes, at or above the threshold (the user sees a wrong first result) or below it (the user sees "Not found").

| Setting | Threshold | Present: correct first result | Present: wrong first result | Present: "Not found" | Absent: found falsely |
|---|---:|---:|---:|---:|---:|
| Registered protocol | 0.74 | 1,293 (72.8 %; 69.2–75.7 %) | 341 (19.2 %; 16.9–22.0 %) | 142 (8.0 %; 6.6–9.6 %) | 929 (52.3 %; 47.6–57.1 %) |
| Registered protocol | 0.78 | 1,233 (69.4 %; 65.6–72.4 %) | 300 (16.9 %; 14.7–19.5 %) | 243 (13.7 %; 11.9–16.1 %) | 637 (35.9 %; 31.4–40.4 %) |
| Own camera removed | 0.74 | 1,185 (66.7 %; 62.7–70.2 %) | 320 (18.0 %; 15.7–20.6 %) | 271 (15.3 %; 13.1–18.0 %) | 882 (49.7 %; 44.7–54.4 %) |
| Own camera removed | 0.78 | 1,070 (60.2 %; 55.8–64.0 %) | 255 (14.4 %; 12.3–16.6 %) | 451 (25.4 %; 22.3–29.3 %) | 586 (33.0 %; 28.7–37.4 %) |

The outcome the user sees, as shares of the 1,776 present queries and of the 1,776 absent (leave-vehicle-out) queries.

- **Ranking is the stage that fails.** At 0.74, 433 queries (24.3 %) have a correct sighting in another camera that is not ranked first, against 50 whose correct first result falls below the threshold and 3 without any correct sighting. 145 of the 433 have their first correct sighting below rank 5; the median rank of the first correct sighting of a Top-1 error is 3.
- **Most ranking failures reach the user as a wrong first result.** 341 of the 433 first results score at least 0.74; the other 92 are reported "Not found". 231 of the wrong first results show another GT vehicle and 202 carry no GT label, 67 of which overlap the query's vehicle.
- **The near-duplicate hides mainly "Not found" failures.** Without it, 35 more queries fail at ranking (468), and the threshold failures more than double (123 against 50 at 0.74), because the correct sightings lose the score that cross-camera DBA takes from the near-duplicate (`experiments/matching_threshold`, Section 4.2). The correct first results drop from 72.8 % to 66.7 % of the present queries.
- **The pre-registered threshold 0.78 trades wrong first results for "Not found":** 41 fewer wrong first results and 101 more "Not found" than at 0.74, and 292 fewer absent queries found falsely.

### 3.4 Why the index misses GT tracklets

| Cause (first stage that loses the GT tracklet) | GT tracklets | Share | Median GT boxes | Shorter than 10 frames | Split (added after the first results) |
|---|---:|---:|---:|---:|---|
| Not detected | 17 | 11.0 % | 2 | 17 | fewer than 3 GT boxes in total: 17; other: 0 |
| Detected, not tracked | 1 | 0.6 % | 4 | 1 | — |
| Merged with another vehicle | 6 | 3.9 % | 75 | 0 | — |
| Fragmented (label rule not met) | 79 | 51.3 % | 72 | 0 | one raw track matched to ≥ 90 % of the GT boxes: 61; to fewer: 16; the track's majority is another vehicle: 2 |
| Removed by the tracklet filter | 51 | 33.1 % | 5 | 48 | too short: 50; too little movement: 1 |
| Label lost after the filter | 0 | 0.0 % | — | 0 | — |
| All uncovered GT tracklets | 154 | 100.0 % |  | 66 |  |

The 154 GT tracklets of S05 that no sighting of their camera covers (Section 2.4), by the first stage that loses them; "shorter than 10 frames" counts GT tracklets with fewer than 10 GT boxes. The split in the last column was added after the first results.

| Missing query (camera / vehicle) | Camera of its other GT tracklet | GT boxes | GT boxes matched by a detection | Cause |
|---|---|---:|---:|---|
| c028/483 | c027 | 155 | 155 | fragmented |
| c028/494 | c029 | 17 | 17 | filtered (static) |
| c034/634 | c033 | 51 | 51 | fragmented |

The three queries whose vehicle has no correct sighting in another camera, and the cause for the vehicle's GT tracklet in the other camera.

**Refinement added after the first results.** The classes of the protocol were computed as registered. Two of them turned out to group different situations, and are split without changing their conditions: all 17 GT tracklets of the class "not detected" have only 1 or 2 GT boxes (12 of them in camera c019 and 2 in c024, with boxes of 2,000 px and more that fill most of the frame), so that no tracker could give them a label, which needs 3 votes; and in 61 of the 79 "fragmented" GT tracklets one raw track follows the vehicle over at least 90 % of its GT boxes, but the label rule rejects that track because the GT boxes cover only part of the track's frames inside the vehicle's annotated span (median 39 %): the GT annotation of these vehicles has gaps (for example a vehicle annotated for 17 frames, then not for 91 frames, then again) while the track continues. 78 of the 79 tracks are kept by the filter and are sightings of the index; they carry no GT label.

- **Half of the uncovered GT tracklets are a matter of the GT, not of the pipeline:** 17 cannot be labelled at all, and 61 are tracked as one sighting that the label rule does not credit. Two of the three missing queries belong to this group (c028/483 and c034/634): their vehicle has an unlabelled sighting in the other camera.
- **The pipeline itself loses mostly very short appearances.** 50 GT tracklets with a median of 5 GT boxes are tracked, but their tracks are shorter than the 10-frame minimum of the tracklet filter; one is removed as static (too little movement; the vehicle of the third missing query, c028/494, in c029). 6 GT tracklets are merged into tracks of other vehicles, 16 are only partly followed by one track, 2 are followed by tracks that mostly show another vehicle, and 1 is detected but never tracked.
- **No GT tracklet is lost by the detector** in the sense of the protocol: every GT tracklet with at least 3 GT boxes has at least 3 of them matched by a detection.
- The uncovered GT tracklets concentrate in c019 (42: 30 removed by the filter and the 12 very large boxes above), c033 (36) and c024 (21).

### 3.5 mAP decomposition: ceiling, ranking and coverage

| Scores | Metric A, index | Restricted reference | Reference (ceiling) | Total gap | 95 % interval | Ranking loss | 95 % interval | Coverage loss | 95 % interval | Primary mAP: index / reference | Rank-1: index / reference |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|
| Cross-camera DBA, registered protocol | 0.639 | 0.687 | 0.748 | −0.109* | −0.123 to −0.095 | −0.048* | −0.059 to −0.039 | −0.061* | −0.070 to −0.051 | 0.690 / 0.748 | 0.755 / 0.821 |
| Cross-camera DBA, own camera removed | 0.636 | 0.680 | 0.741 | −0.104* | −0.118 to −0.091 | −0.043* | −0.053 to −0.035 | −0.061* | −0.071 to −0.051 | 0.687 / 0.741 | 0.735 / 0.802 |
| Cosine similarity | 0.616 | 0.656 | 0.715 | −0.099* | −0.112 to −0.087 | −0.041* | −0.049 to −0.033 | −0.058* | −0.068 to −0.049 | 0.664 / 0.715 | 0.757 / 0.813 |
| Cross-camera DBA, registered protocol, relaxed GT labels (diagnostic) | 0.684 | 0.716 | 0.748 | −0.064* | −0.074 to −0.054 | −0.031* | −0.040 to −0.024 | −0.032* | −0.039 to −0.025 | 0.700 / 0.748 | 0.792 / 0.821 |

Metric A (GT-tracklet-normalised, Section 2.4) of the index, of the reference gallery restricted to the 1,625 GT tracklets that the index covers, and of the full reference gallery of 1,779 GT tracklets; each gallery scored with the method of its row (cross-camera DBA computed on that gallery). Total gap = index − reference; ranking loss = index − restricted reference; coverage loss = restricted reference − reference. * marks a difference whose 95 % interval excludes zero. In the reference every GT tracklet is one gallery entry, so its metric A equals its primary mAP. The last row uses the relaxed GT labels of the diagnostic below.

| Quantity (S05, registered protocol) | GT labels of the index | Relaxed GT labels (diagnostic) |
|---|---:|---:|
| Sightings with a GT label | 1,681 | 1,818 |
| GT tracklets covered | 1,625 | 1,704 |
| Queries without a correct sighting in another camera | 3 | 1 |
| Top-1 errors | 433 | 369 |
| Rank-1 | 0.755 | 0.792 (+0.037*, +0.028 to +0.048) |
| Metric A | 0.639 | 0.684 (+0.045*, +0.035 to +0.055) |
| Primary photo-search mAP | 0.690 | 0.700 |

**Relaxed GT labels (diagnostic, added after the first results).** An unlabelled sighting takes its most-voted GT id when that id has at least 3 votes: the label rule without its 50 % condition. This relabels 137 of the 767 unlabelled sightings. The diagnostic bounds how much of the measured failure the label rule causes; it is an upper bound, because a long track with a few votes for one vehicle may mostly show another. It selects and changes nothing.

- **The ceiling is low.** A gallery of GT tracklets, cut and embedded like the index and scored with cross-camera DBA, reaches metric A 0.748 and Rank-1 0.821 on S05 (0.741 and 0.802 without the near-duplicate; S02: 0.945 with cosine, `experiments/detector_tracker_search`, Section 8). The Re-ID model, selected on S02, ranks a GT tracklet of another vehicle first for 17.9 % of the S05 queries (19.8 % without the near-duplicate) before any detection or tracking error enters; the index misses Rank-1 for 24.5 % (26.5 %).
- **Detection and tracking cost −0.109 under metric A, −0.048 from ranking and −0.061 from coverage.** The split is the same without the near-duplicate (−0.043 and −0.061) and with cosine similarity (−0.041 and −0.058). On S02 the coverage loss of the same pipeline was five times the ranking loss (−0.114 against −0.023, with cosine); on S05 the two are of similar size. The ranking loss is not only the Re-ID model applied to tracker boxes. It also holds the distractors of the index that the GT does not annotate (vehicles seen by one camera, false and static detections): the first result of 93 of the 433 Top-1 errors (21.5 %) has no GT overlap, which cannot occur in the reference gallery, whose every entry is a GT tracklet (Section 4). It holds fragments and mixed tracks as well, and, as on S02, the difference in crop style: the reference and the queries are cut from GT boxes drawn with a margin, the index from the tighter boxes of the tracker.
- **A large part of both losses is the label rule.** With relaxed labels the coverage loss halves (−0.061 to −0.032) and the ranking loss falls by a third (−0.048 to −0.031); Rank-1 rises from 0.755 to 0.792 and 64 Top-1 errors disappear. Of the 75 GT tracklets that remain uncovered, 50 are those removed by the filter and 17 those with fewer than 3 GT boxes.

---

## 4. Attributes of Top-1 errors

![Figure 2](results/figures/fig2_attributes.png)

*Figure 2. Top-1 error rate per bin with 95 % intervals (vehicle bootstrap) and the number of present queries in each bin; dashed: the overall error rate (24.4 %). Last panel: the score margin between the best non-correct sighting W and the best correct sighting C, for Top-1 errors and for correct Top-1 results.*

| Attribute | Bin | Present queries | Top-1 errors | Error rate | 95 % interval | Share of the errors | Share of the correct results |
|---|---|---:|---:|---:|---|---:|---:|
| Longest side of the query box (px) | 100–199 | 37 | 29 | 78.4 % | 64.7–90.3 % | 6.7 % | 0.6 % |
|  | 200–399 | 458 | 169 | 36.9 % | 32.4–41.9 % | 39.0 % | 21.5 % |
|  | 400 and above | 1,281 | 235 | 18.3 % | 15.7–21.7 % | 54.3 % | 77.9 % |
| Correct sightings available | 1 | 104 | 61 | 58.7 % | 47.3–70.1 % | 14.1 % | 3.2 % |
|  | 2–3 | 589 | 240 | 40.7 % | 35.7–46.0 % | 55.4 % | 26.0 % |
|  | 4–7 | 394 | 81 | 20.6 % | 16.1–25.4 % | 18.7 % | 23.3 % |
|  | 8 and above | 689 | 51 | 7.4 % | 5.4–9.6 % | 11.8 % | 47.5 % |
| Occlusion of the query box | 0 | 1,474 | 337 | 22.9 % | 20.0–26.1 % | 77.8 % | 84.7 % |
|  | above 0 to 0.1 | 177 | 55 | 31.1 % | 24.5–38.2 % | 12.7 % | 9.1 % |
|  | above 0.1 to 0.3 | 111 | 33 | 29.7 % | 21.6–39.3 % | 7.6 % | 5.8 % |
|  | above 0.3 | 14 | 8 | 57.1 % | 28.6–83.4 % | 1.8 % | 0.4 % |
| Query box at the frame border | yes | 824 | 177 | 21.5 % | 18.4–25.7 % | 40.9 % | 48.2 % |
|  | no | 952 | 256 | 26.9 % | 23.5–30.4 % | 59.1 % | 51.8 % |
| Size of the best correct sighting C (px) | below 100 | 10 | 7 | 70.0 % | 41.6–100.0 % | 1.6 % | 0.2 % |
|  | 100–199 | 331 | 104 | 31.4 % | 25.9–37.3 % | 24.0 % | 16.9 % |
|  | 200–399 | 1,126 | 278 | 24.7 % | 21.4–28.7 % | 64.2 % | 63.1 % |
|  | 400 and above | 309 | 44 | 14.2 % | 10.1–18.8 % | 10.2 % | 19.7 % |
| Occlusion of C | 0 | 738 | 143 | 19.4 % | 15.9–23.6 % | 33.0 % | 44.3 % |
|  | above 0 to 0.1 | 882 | 247 | 28.0 % | 24.6–32.0 % | 57.0 % | 47.3 % |
|  | above 0.1 to 0.3 | 145 | 39 | 26.9 % | 19.2–35.5 % | 9.0 % | 7.9 % |
|  | above 0.3 | 11 | 4 | 36.4 % | 0.0–75.0 % | 0.9 % | 0.5 % |
| C at the frame border | yes | 102 | 11 | 10.8 % | 5.2–17.5 % | 2.5 % | 6.8 % |
|  | no | 1,674 | 422 | 25.2 % | 22.4–28.6 % | 97.5 % | 93.2 % |
| Size of the best non-correct sighting W (px) | below 100 | 62 | 12 | 19.4 % | 9.3–35.5 % | 2.8 % | 3.7 % |
|  | 100–199 | 394 | 82 | 20.8 % | 16.1–26.0 % | 18.9 % | 23.2 % |
|  | 200–399 | 1,084 | 288 | 26.6 % | 23.0–30.7 % | 66.5 % | 59.3 % |
|  | 400 and above | 236 | 51 | 21.6 % | 16.2–28.1 % | 11.8 % | 13.8 % |
| Occlusion of W | 0 | 550 | 120 | 21.8 % | 18.1–26.2 % | 27.7 % | 32.0 % |
|  | above 0 to 0.1 | 857 | 209 | 24.4 % | 20.5–28.8 % | 48.3 % | 48.3 % |
|  | above 0.1 to 0.3 | 293 | 81 | 27.6 % | 22.1–34.0 % | 18.7 % | 15.8 % |
|  | above 0.3 | 76 | 23 | 30.3 % | 18.5–48.8 % | 5.3 % | 3.9 % |
| W at the frame border | yes | 122 | 27 | 22.1 % | 14.6–31.0 % | 6.2 % | 7.1 % |
|  | no | 1,654 | 406 | 24.5 % | 21.8–28.0 % | 93.8 % | 92.9 % |
| W overlaps the query's vehicle (label-rule vote) | yes | 176 | 68 | 38.6 % | 30.5–48.5 % | 15.7 % | 8.0 % |
|  | no | 1,600 | 365 | 22.8 % | 19.9–26.3 % | 84.3 % | 92.0 % |
| The query's vehicle has a correct sighting in the camera of W | yes | 614 | 102 | 16.6 % | 13.5–20.7 % | 23.6 % | 38.1 % |
|  | no | 1,162 | 331 | 28.5 % | 24.9–33.0 % | 76.4 % | 61.9 % |

All 1,776 present queries (Section 2.4: Q = the query's GT box, C = the best-ranked correct sighting, W = the best-ranked sighting that is not correct; a Top-1 error ranks W above C). Error rate = Top-1 errors ÷ present queries of the bin, with its 95 % interval (vehicle bootstrap); the last two columns give the distribution of the bins among the 433 errors and among the 1,343 correct Top-1 results. Occlusion is the share of the box covered by other GT boxes; sizes are longest sides in pixels. No query box has a longest side below 100 px.

| Score margin | Top-1 errors: s(W) − s(C) | Correct Top-1 results: s(C) − s(W) |
|---|---:|---:|
| up to 0.01 | 88 (20.3 %) | 109 (8.1 %) |
| 0.01–0.03 | 75 (17.3 %) | 189 (14.1 %) |
| 0.03–0.10 | 157 (36.3 %) | 460 (34.3 %) |
| above 0.10 | 113 (26.1 %) | 585 (43.6 %) |
| median | 0.047 | 0.085 |

The score margin between W and C: for Top-1 errors how far W lies above C, for correct Top-1 results how far C lies above W; no two scores are equal.

| Wrong first sighting of a Top-1 error | Top-1 errors | Share |
|---|---:|---:|
| another GT vehicle | 231 | 53.3 % |
| unlabelled, overlaps the query's vehicle | 67 | 15.5 % |
| unlabelled, overlaps another GT vehicle | 42 | 9.7 % |
| unlabelled, no GT overlap | 93 | 21.5 % |

- **The number of correct sightings matters most.** A query whose vehicle has one correct sighting in the other cameras fails in 58.7 % of the cases, one with eight or more in 7.4 %: with more sightings of the vehicle, one of them is more likely to resemble the query more than any other vehicle does.
- **Small query boxes fail more often** (78.4 % with a longest side of 100–199 px, 18.3 % at 400 px and above), and so do small correct sightings (31.4 % at 100–199 px against 14.2 % at 400 px and above). The size of W hardly matters.
- **Occlusion goes with errors only when it is strong.** Queries whose box is more than 30 % covered by other GT boxes fail in 57.1 % of the cases (8 of 14), slightly covered ones in about 30 %, uncovered ones in 22.9 %. Truncation at the frame border goes with fewer errors (21.5 % against 26.9 % for the query): the largest GT box of a vehicle is often the one closest to the camera, cut by the bottom border but large.
- **A tenth of the queries meet a wrong candidate that overlaps their own vehicle.** For 176 queries the best non-correct sighting has label-rule votes for the query's vehicle (a fragment, or a track that switched between vehicles); they fail in 38.6 % of the cases against 22.8 %.
- **Many errors are near-ties.** 20.3 % of the errors are decided by at most 0.01 and 37.6 % by at most 0.03; the median margin is 0.047 for errors and 0.085 for correct results.
- **Errors concentrate in a few cameras** (Figure 3). Queries from c018–c020, c023–c025 and c028 almost never fail (0–6 %); queries from c010 (72 %), c016 (41 %), c026, c033 and c035 (37–40 %) often do. The pair of c033 and c036 alone holds 56 errors (30 + 26) among the 183 queries whose first result lies in the other camera of the pair.

![Figure 3](results/figures/fig3_cameras.png)

*Figure 3. Left: Top-1 error rate of the queries from each camera with 95 % intervals and the counts (errors / present queries). Right: Top-1 errors by query camera and camera of the wrong first sighting (counts of 8 and more written).*

| Query camera | Camera of the first result | Top-1 errors | Queries whose first result lies in that camera |
|---|---|---:|---:|
| c033 | c036 | 30 | 90 |
| c036 | c033 | 26 | 93 |
| c035 | c033 | 17 | 36 |
| c035 | c034 | 16 | 87 |
| c033 | c029 | 12 | 22 |
| c016 | c036 | 11 | 12 |
| c029 | c033 | 10 | 16 |
| c034 | c033 | 10 | 20 |

The eight camera pairs with the most Top-1 errors, with the number of present queries whose first result lies in that camera.

---

## 5. Labelled sample of Top-1 errors

The 60 cases were drawn from the 433 Top-1 errors of the registered protocol (Section 2.5): 28 rank a sighting of another GT vehicle first and 32 an unlabelled sighting (the population: 231 and 202). The first result of 51 of them scores at least 0.74. The labels are those of the cross-check by a person (`results/labels_human.csv`, Section 6); the labels assigned by the AI model (`results/labels_agent.csv`) are compared with them in Section 6. Every case image is in `results/cases/`.

| Primary cause | Cases | Share | 95 % interval (Wilson) | B with another GT id | B unlabelled | First result at or above 0.74 | Cases in Figure 5 |
|---|---:|---:|---|---:|---:|---:|---|
| GT doubt | 6 | 10.0 % | 4.7–20.1 % | 1 | 5 | 6 | C09, C14, C24 |
| Crop problem | 4 | 6.7 % | 2.6–15.9 % | 0 | 4 | 3 | C06, C19, C21 |
| Heavy occlusion | 0 | 0.0 % | 0.0–6.0 % | 0 | 0 | 0 | — |
| Truncated, small or blurred crop | 17 | 28.3 % | 18.5–40.8 % | 7 | 10 | 14 | C01, C02, C03 |
| Viewpoint change | 21 | 35.0 % | 24.2–47.6 % | 13 | 8 | 19 | C07, C11, C12 |
| Look-alike | 11 | 18.3 % | 10.6–29.9 % | 7 | 4 | 9 | C04, C05, C10 |
| Other | 1 | 1.7 % | 0.3–8.9 % | 0 | 1 | 0 | C16 |
| All | 60 | 100.0 % |  | 28 | 32 | 51 |  |

Primary causes by the precedence of Section 2.5; 95 % Wilson intervals. "B with another GT id" / "B unlabelled": the GT label of the wrong first sighting.

![Figure 5](results/figures/fig5_cases_human.jpg)

*Figure 5. The first three cases of each primary cause, by the labels of the cross-check, in case id order (no selection by eye). Each case shows the query crop (A), the thumbnail of the wrong top-1 sighting (B) and the thumbnail of the best-ranked correct sighting (C); the full comparison images are `results/cases/<case id>.jpg`.*

| Field | Value: cases (share; 95 % Wilson interval) |
|---|---|
| Similarity of A and B | 1: 29 (48.3 %; 36.2–60.7 %); 2: 21 (35.0 %; 24.2–47.6 %); 3: 9 (15.0 %; 8.1–26.1 %); unclear: 1 (1.7 %; 0.3–8.9 %) |
| GT doubt | yes: 6 (10.0 %; 4.7–20.1 %); no: 54 (90.0 %; 79.9–95.3 %) |
| Crop problem | none: 56 (93.3 %; 84.1–97.4 %); other_vehicle: 4 (6.7 %; 2.6–15.9 %) |
| Query and C show the same side | yes: 19 (31.7 %; 21.3–44.2 %); no: 41 (68.3 %; 55.8–78.7 %) |
| View of the query | front: 16 (26.7 %; 17.1–39.0 %); rear: 23 (38.3 %; 27.1–51.0 %); side: 21 (35.0 %; 24.2–47.6 %) |
| View of C | front: 23 (38.3 %; 27.1–51.0 %); rear: 15 (25.0 %; 15.8–37.2 %); side: 22 (36.7 %; 25.6–49.3 %) |
| View of B | front: 16 (26.7 %; 17.1–39.0 %); rear: 21 (35.0 %; 24.2–47.6 %); side: 23 (38.3 %; 27.1–51.0 %) |
| Occlusion of the query | none: 51 (85.0 %; 73.9–91.9 %); partial: 9 (15.0 %; 8.1–26.1 %) |
| Occlusion of B | none: 37 (61.7 %; 49.0–72.9 %); partial: 23 (38.3 %; 27.1–51.0 %) |
| Occlusion of C | none: 51 (85.0 %; 73.9–91.9 %); partial: 9 (15.0 %; 8.1–26.1 %) |
| Query truncated | no: 60 (100.0 %; 94.0–100.0 %) |
| B truncated | yes: 1 (1.7 %; 0.3–8.9 %); no: 59 (98.3 %; 91.1–99.7 %) |
| C truncated | no: 60 (100.0 %; 94.0–100.0 %) |
| Query too small or blurred | yes: 8 (13.3 %; 6.9–24.2 %); no: 52 (86.7 %; 75.8–93.1 %) |
| B too small or blurred | yes: 14 (23.3 %; 14.4–35.4 %); no: 46 (76.7 %; 64.6–85.6 %) |
| C too small or blurred | yes: 5 (8.3 %; 3.6–18.1 %); no: 55 (91.7 %; 81.9–96.4 %) |
| Type of A | sedan: 19 (31.7 %; 21.3–44.2 %); suv: 29 (48.3 %; 36.2–60.7 %); pickup: 7 (11.7 %; 5.8–22.2 %); van: 3 (5.0 %; 1.7–13.7 %); bus: 2 (3.3 %; 0.9–11.4 %) |
| Type of B | sedan: 20 (33.3 %; 22.7–45.9 %); suv: 26 (43.3 %; 31.6–55.9 %); pickup: 7 (11.7 %; 5.8–22.2 %); van: 3 (5.0 %; 1.7–13.7 %); bus: 2 (3.3 %; 0.9–11.4 %); other: 1 (1.7 %; 0.3–8.9 %); unclear: 1 (1.7 %; 0.3–8.9 %) |
| Colour of A | white: 15 (25.0 %; 15.8–37.2 %); black: 12 (20.0 %; 11.8–31.8 %); silver_grey: 20 (33.3 %; 22.7–45.9 %); red: 7 (11.7 %; 5.8–22.2 %); blue: 3 (5.0 %; 1.7–13.7 %); other: 3 (5.0 %; 1.7–13.7 %) |
| Colour of B | white: 15 (25.0 %; 15.8–37.2 %); black: 14 (23.3 %; 14.4–35.4 %); silver_grey: 18 (30.0 %; 19.9–42.5 %); red: 8 (13.3 %; 6.9–24.2 %); blue: 2 (3.3 %; 0.9–11.4 %); other: 3 (5.0 %; 1.7–13.7 %) |

Every field of the sheet; values with no case are omitted. Same side is derived from the views of the query and of C.

| Regardless of the precedence (60 cases) | Cases |
|---|---:|
| B has the type and colour of A (similarity 1 or 2) | 50 (83.3 %; 72.0–90.7 %) |
| B looks like the same model (similarity 1) | 29 (48.3 %; 36.2–60.7 %) |
| The query and C show different sides | 41 (68.3 %; 55.8–78.7 %) |
| At least one of the three crops partly or heavily occluded | 30 (50.0 %; 37.7–62.3 %) |
| At least one of the three crops heavily occluded | 0 (0.0 %; 0.0–6.0 %) |
| At least one crop truncated, too small or blurred | 20 (33.3 %; 22.7–45.9 %) |
| GT doubt, B with another GT id | 1 of 28 |
| GT doubt, B unlabelled and overlapping the query's vehicle (automatic) | 4 of 8 |
| GT doubt, B unlabelled and overlapping another vehicle (automatic) | 1 of 7 |
| GT doubt, B unlabelled without GT overlap (automatic) | 0 of 17 |

The label fields regardless of the precedence; the last four rows set GT doubt beside the automatic kind of B (its GT label and its most-voted GT id, Section 2.4).

- **Viewpoint change is the most frequent primary cause (35.0 %, 24.2–47.6 %).** In 41 of the 60 cases the query and its best correct sighting show different sides of the vehicle (front against rear in 14 of them), and in 29 of these 41 the wrong vehicle is seen from the query's side.
- **Truncated, small or blurred crops come second (28.3 %, 18.5–40.8 %).** At least one of the three crops is affected in 20 cases, and in 17 this is the primary cause; most often it is the wrong sighting that is too small or blurred (14 cases). The intervals of the two most frequent causes overlap, so their order is uncertain.
- **The wrong vehicle usually resembles the query vehicle.** It has the type and colour of the query vehicle in 50 of the 60 cases and looks like the same model in 29; in 11 cases look-alike is the primary cause. Typical are fleets and popular models: identical green shuttle buses (C07, C13), white and silver mid-size SUVs, full-size pickups, two greenish-grey compact SUVs that are confused in both directions (C39, C57).
- **A tenth of the sampled errors may not be errors (GT doubt, 10.0 %, 4.7–20.1 %).** In 6 cases B shows a vehicle that cannot be told from the query vehicle in any comparable detail; 5 of them have no GT label. The labels are in line with the automatic description: 4 of the 8 sampled sightings that overlap the query's vehicle by the label-rule votes are labelled GT doubt, against none of the 17 without any GT overlap.
- **Crop problems are rare:** in 4 cases another vehicle dominates one of the crops, among them one sighting whose thumbnail is dominated by a silver pickup in front of the tracked dark pickup and which is the wrong first result of two queries (C06, C19).
- **No sampled error has a heavily occluded crop.** Partial occlusion by poles, signs and other vehicles is frequent (30 cases) but is not by itself a cause in the precedence.

**Two judgements of the AI labelling that the conventions do not state.** Thin poles and wires that cross a crop were not counted as occlusion; thick poles, signs and vehicles were. For vehicles seen from above (cameras c025 and c035), the view was taken as front or rear when that end of the vehicle was visible and as side otherwise; these views were the hardest to label.

---

## 6. Cross-check by a person

**Status: done for all 60 cases.** An author checked all 60 cases on the page and set every field to their own judgement. The resulting sheet is `results/labels_human.csv`; its shares are the main result of Section 5, and the labels assigned by the AI model (`results/labels_agent.csv`) are the comparison.

Procedure:
1. `crosscheck.html`, opened from this directory in a browser, shows the cases in the order of `results/crosscheck_order.csv` with their images and the definitions of the sheet. It loads the images from `results/cases/`, needs no server or network, and does not show the labels of `results/labels_agent.csv`.
2. The page exports the sheet as CSV, saved as `results/labels_human.csv`. The derived fields are left empty there and are recomputed by `labels.py`.
3. `uv run python agreement.py` compares the two sheets and reports, per field and for the derived same side and primary cause, the percent agreement and Cohen's kappa with 95 % intervals from a bootstrap over the cases, and the confusion table of the primary cause (`results/agreement.json`). It refuses case ids or identification columns that do not match the sample labels and cases with only some fields filled.
4. `uv run python summarise_labels.py --human` computes the shares of Section 5 (`results/labels_summary_human.json`) and Figure 5.

| Field | Agreement | 95 % interval | Cohen's kappa | 95 % interval |
|---|---:|---|---:|---|
| Similarity of A and B | 77 % | 65–87 % | 0.62 | 0.44 to 0.78 |
| GT doubt | 90 % | 82–97 % | 0.62 | 0.29 to 0.85 |
| Crop problem | 97 % | 92–100 % | 0.73 | 0.00 to 1.00 |
| Query and C show the same side | 83 % | 73–92 % | 0.61 | 0.35 to 0.81 |
| View of the query | 85 % | 75–93 % | 0.78 | 0.63 to 0.90 |
| View of C | 85 % | 75–93 % | 0.77 | 0.62 to 0.90 |
| View of B | 95 % | 88–100 % | 0.93 | 0.83 to 1.00 |
| Occlusion of the query | 97 % | 92–100 % | 0.88 | 0.66 to 1.00 |
| Occlusion of B | 95 % | 88–100 % | 0.89 | 0.76 to 1.00 |
| Occlusion of C | 97 % | 92–100 % | 0.88 | 0.67 to 1.00 |
| Query truncated | 100 % | 100–100 % | undefined | — |
| B truncated | 100 % | 100–100 % | 1.00 | 1.00 to 1.00 |
| C truncated | 100 % | 100–100 % | undefined | — |
| Query too small or blurred | 92 % | 83–98 % | 0.51 | 0.00 to 0.85 |
| B too small or blurred | 82 % | 72–90 % | 0.29 | 0.00 to 0.55 |
| C too small or blurred | 95 % | 88–100 % | 0.55 | 0.00 to 1.00 |
| Type of A | 100 % | 100–100 % | 1.00 | 1.00 to 1.00 |
| Type of B | 98 % | 95–100 % | 0.98 | 0.92 to 1.00 |
| Colour of A | 82 % | 72–90 % | 0.77 | 0.64 to 0.87 |
| Colour of B | 85 % | 75–93 % | 0.81 | 0.68 to 0.92 |
| Primary cause (derived) | 63 % | 52–75 % | 0.52 | 0.35 to 0.66 |

Agreement between the labels of the person and of the AI model on the 60 cases; 95 % percentile intervals from a bootstrap over the cases. Kappa is undefined where both sheets use one and the same value throughout.

| AI label \ person | GT doubt | Crop problem | Heavy occlusion | Truncated, small or blurred crop | Viewpoint change | Look-alike | Other | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GT doubt | 6 | 0 | 0 | 1 | 3 | 2 | 0 | 12 |
| Crop problem | 0 | 3 | 0 | 1 | 0 | 0 | 0 | 4 |
| Heavy occlusion | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Truncated, small or blurred crop | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 7 |
| Viewpoint change | 0 | 1 | 0 | 5 | 16 | 2 | 1 | 25 |
| Look-alike | 0 | 0 | 0 | 2 | 2 | 6 | 0 | 10 |
| Other | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 2 |
| All | 6 | 4 | 0 | 17 | 21 | 11 | 1 | 60 |

Primary cause of each case by the AI labels (rows) and by the person (columns), in cases.

| Quantity (60 cases) | Cross-check by a person | AI labels |
|---|---:|---:|
| Primary cause: GT doubt | 6 (10.0 %; 4.7–20.1 %) | 12 (20.0 %; 11.8–31.8 %) |
| Primary cause: Crop problem | 4 (6.7 %; 2.6–15.9 %) | 4 (6.7 %; 2.6–15.9 %) |
| Primary cause: Heavy occlusion | 0 (0.0 %; 0.0–6.0 %) | 0 (0.0 %; 0.0–6.0 %) |
| Primary cause: Truncated, small or blurred crop | 17 (28.3 %; 18.5–40.8 %) | 7 (11.7 %; 5.8–22.2 %) |
| Primary cause: Viewpoint change | 21 (35.0 %; 24.2–47.6 %) | 25 (41.7 %; 30.1–54.3 %) |
| Primary cause: Look-alike | 11 (18.3 %; 10.6–29.9 %) | 10 (16.7 %; 9.3–28.0 %) |
| Primary cause: Other | 1 (1.7 %; 0.3–8.9 %) | 2 (3.3 %; 0.9–11.4 %) |
| B has the type and colour of A (similarity 1 or 2) | 50 (83.3 %; 72.0–90.7 %) | 49 (81.7 %; 70.1–89.4 %) |
| B looks like the same model (similarity 1) | 29 (48.3 %; 36.2–60.7 %) | 33 (55.0 %; 42.5–66.9 %) |
| The query and C show different sides | 41 (68.3 %; 55.8–78.7 %) | 41 (68.3 %; 55.8–78.7 %) |
| At least one of the three crops partly or heavily occluded | 30 (50.0 %; 37.7–62.3 %) | 33 (55.0 %; 42.5–66.9 %) |
| At least one of the three crops heavily occluded | 0 (0.0 %; 0.0–6.0 %) | 0 (0.0 %; 0.0–6.0 %) |
| At least one crop truncated, too small or blurred | 20 (33.3 %; 22.7–45.9 %) | 9 (15.0 %; 8.1–26.1 %) |
| GT doubt, B with another GT id | 1 of 28 | 4 of 28 |
| GT doubt, B unlabelled and overlapping the query's vehicle (automatic) | 4 of 8 | 5 of 8 |
| GT doubt, B unlabelled and overlapping another vehicle (automatic) | 1 of 7 | 1 of 7 |
| GT doubt, B unlabelled without GT overlap (automatic) | 0 of 17 | 2 of 17 |

The shares of both sheets, with 95 % Wilson intervals; the last four rows as in Section 5.

- **The primary cause agrees in 38 of the 60 cases (63 %, 52–75 %; kappa 0.52, 0.35 to 0.66),** the single fields in 77–100 %. The primary cause agrees less than any field because a difference in one field can change it through the precedence.
- **Truncated, small or blurred crop rises from 7 to 17 cases.** All 7 cases of the AI labels are confirmed and 10 are added: 5 from viewpoint change, 2 from look-alike and 1 each from GT doubt, crop problem and other. In 9 of the 10 the person marked a crop as too small or blurred that the AI labels had not; in the tenth (C60) the person recorded no merged sighting, and the blurred crop that both sheets record became the cause. Whether the wrong sighting is too small or blurred has the lowest kappa of all fields (0.29).
- **GT doubt falls from 12 to 6 cases.** The 6 are all among the 12 of the AI labels; the others became viewpoint change (3), look-alike (2) and truncated, small or blurred crop (1).
- **Viewpoint change falls from 25 to 21 cases and stays the most frequent cause;** the second place passes from GT doubt to truncated, small or blurred crops. Look-alike (10 to 11), crop problem (4 and 4) and heavy occlusion (0 and 0) hardly change.
- **The resemblance of the wrong vehicle holds under both sheets:** the same type and colour in 83.3 % (AI labels: 81.7 %), and a different side of the vehicle in the correct sighting in 68.3 % (68.3 %). The same model is seen less often (48.3 % against 55.0 %).

The page and the script were tested: in a headless browser, the page loads the images, keeps entries across a reload, exports a sheet that `agreement.py` accepts and imports it again, and a refused import (a value not on the sheet) leaves the stored entries unchanged; `agreement.py` was run on sheets with 1, 5 and 60 labelled cases and refused sheets with an unknown case id, a changed sighting id and a partly filled case.

---

## 7. Suggested timelines

The suggested timelines of the demo are groups of the linking stored in the index (average linkage at 0.70, gap ≤ 60 s). `experiments/timeline_linking` (Section 9) evaluated them once on S05: the linking recovers 72 of the 337 vehicles exactly (21 %, S02: 68 %), its pairwise precision is 0.689 and its recall 0.695, and four of its five largest groups chain 2 to 5 GT vehicles across 15 to 18 cameras. Its diagnostics attribute the loss to look-alike vehicles that the threshold of 0.70, chosen on S02, admits in the larger and more varied S05 gallery, not to the time gate.

![Figure 6](results/figures/fig6_group.jpg)

*Figure 6. The largest group of the S05 linking (group 10): its 32 sightings in time order, with camera, start time and GT label; the frame colour marks the GT vehicle.*

The largest group shows this failure: it joins 32 sightings in 16 cameras of five different Jeep Wranglers (two- and four-door, silver, white and blue) and three unlabelled sightings. The same resemblance that ranks a look-alike above the correct sighting in photo search (Section 5) links whole sightings of different vehicles here, and once linked, a group offers all of them as one suggested timeline.

---

## 8. Conclusions

1. **Ranking is the stage at which the final system fails on S05.** At 0.74, 433 of the 1,776 present queries (24.4 %) have a correct sighting that is not ranked first, against 50 "Not found" failures of a correct first result and 3 queries without any correct sighting. The ranking failures are mostly a limit of the Re-ID model on S05: a gallery of GT tracklets with the same crops, model and matching misses Rank-1 for 17.9 % of the queries, against 24.5 % for the index. The difference includes the distractors that the GT does not annotate (the first result of 21.5 % of the Top-1 errors has no GT overlap), fragments and the crop style of the tracker boxes.
2. **The typical error is a vehicle of the same type, colour and often model, while the correct sighting shows the query vehicle from another side.** This holds for most of the labelled sample (same type and colour 83.3 %, 72.0–90.7 %; different side 68.3 %, 55.8–78.7 %), and in about half of it the vehicles look like the same model (48.3 %, 36.2–60.7 %); viewpoint change is the most frequent primary cause (35.0 %, 24.2–47.6 %), followed by truncated, small or blurred crops (28.3 %, 18.5–40.8 %). Errors are more frequent for vehicles with few correct sightings, for small boxes, and in a few cameras (c010, c016, c026, c033, c035).
3. **Heavily occluded views are not a typical failure in this data.** None of the 60 sampled errors has a heavily occluded crop; strong overlap of the query box with other GT boxes is rare (14 queries) though error-prone.
4. **The GT label rule makes part of the measured failure.** 78 of the 154 uncovered GT tracklets are not lost by the pipeline, 46.7 % of the wrong first sightings carry no GT label, a tenth of the sampled errors (10.0 %, 4.7–20.1 %) show a vehicle that cannot be told from the query vehicle in any comparable detail, and relaxing the label rule shrinks the gap to the GT-tracklet ceiling from −0.109 to −0.064. The registered S05 numbers of the earlier experiments are therefore conservative.
5. **The pipeline itself loses mostly short appearances:** 50 GT tracklets are tracked but shorter than the 10-frame minimum of the tracklet filter.
6. **Suggested timelines fail in the same way as photo search, at a larger scale:** linking chains look-alike vehicles into groups that span many cameras.

---

## 9. Limitations

- **Descriptive only.** The attributes are correlated with each other (box size, camera, number of correct sightings); the error rates per bin describe associations and do not separate their effects.
- **The evaluation depends on the GT label rule and on the GT annotation.** The GT annotates only vehicles seen by two or more cameras and has gaps within the annotated span of some vehicles; unlabelled sightings are therefore ambiguous. The kinds of unlabelled sightings rest on the votes of the label rule, and the relaxed labels are an upper bound of the label rule's effect (a long track with three votes for one vehicle may mostly show another).
- **The occlusion measure uses GT boxes only.** GT boxes are drawn with a margin, which overstates overlaps, and occluders that the GT does not annotate (single-camera vehicles, poles, signs, trees) are missed; the labelled sample shows that such occluders are common.
- **The queries are GT crops of the indexed videos.** Their near-duplicate in the own camera raises the scores of the correct sightings under cross-camera DBA; every score-dependent number is also given without it, and photos from outside the videos would likely fail more often at the threshold.
- **The reference gallery holds the query's own GT tracklet,** an even closer near-duplicate than the sighting in the index, so the ranking loss of the registered protocol is overstated; the variant with the own camera removed has no such effect and gives a similar split.
- **The labelled sample is small, and its labels are the judgement of one person.** 60 cases give wide intervals; colour shades, the view of vehicles seen from above and GT doubt are matters of judgement; the conventions were fixed before labelling, but the person and the AI model agree only moderately on the primary cause (kappa 0.52, Section 6), and the share of truncated, small or blurred crops depends most on who labels (28.3 % against 11.7 %). The Wilson intervals treat the cases as independent, although several cases share a vehicle or a sighting (for example C01 and C14, C07 and C13, C06 and C19, C46 and C56, C39 and C57).
- **The primary cause depends on the precedence.** GT doubt and viewpoint change come before look-alike, so look-alikes seen from another side count as viewpoint change; the field shares regardless of the precedence are given beside.
- **Two analyses were added after the first results:** the split of the coverage classes and the relaxed GT labels (Sections 3.4 and 3.5). They select and change nothing.
- **One scenario.** S05 is the only held-out scenario with GT; the Re-ID checkpoint was selected on S02.

---

## 10. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment; depends on `vehicle_search` (editable); the library versions of `experiments/matching_threshold` |
| `common.py` | Paths, the frozen index and its queries, the registered ranking, bootstrap resamples, JSON and per-query helpers |
| `prepare.py` | Copies the stage caches of the index (detections, raw tracks, tracklets) and the S05 query embeddings of `experiments/matching_threshold` into `cache/`; its docstring gives the order of the scripts |
| `reference.py` | Re-creates and checks the query embeddings (and writes them when no earlier ones exist); the reference gallery of GT tracklets (`results/reference.json`) |
| `stages.py` | Votes of the GT label rule for every sighting; the cause for every uncovered GT tracklet (`results/coverage.json`) |
| `decompose.py` | Returned sightings, stage classes, user outcomes, absent and missing queries, the mAP decomposition and the relaxed-label diagnostic (`results/decomposition.json`, `results/per_query.json`) |
| `attributes.py` | Attributes of Top-1 errors and correct results (`results/attributes.json`, `results/attributes_per_query.json`) |
| `labels.py` | The label sheet: fields, values, definitions, the derived fields and the precedence of the primary cause |
| `sample.py` | The sample of 60 Top-1 errors, the cross-check order and the sheet of the cross-check (`results/sample.csv`, `results/sample.json`, `results/crosscheck_order.csv`, `results/labels_human.csv`) |
| `case_images.py` | One comparison image per case (`results/cases/`) |
| `results/labels_agent.csv` | The sample labels (Section 2.5) |
| `summarise_labels.py` | Shares of causes and fields with Wilson intervals and the figure of representative cases: of the AI labels (`results/labels_summary.json`, `results/figures/fig5_cases.jpg`) and, with `--human`, of the cross-check (`results/labels_summary_human.json`, Figure 5) |
| `crosscheck_page.py`, `crosscheck.html` | The page of the cross-check by a person (Section 6) |
| `results/labels_human.csv` | The labels of the cross-check by a person (Section 6) |
| `agreement.py` | Agreement between the sample labels and the labels of the cross-check (`results/agreement.json`) |
| `report_tables.py` | Generates every table of this report from the result files; `--check` verifies that each appears verbatim here |
| `plot_results.py` | Figures 1, 2, 3 and 6 (`results/figures/`) |

The query embeddings, the reference gallery, the copied stage caches and the sighting votes are build outputs under `cache/` and are not committed.
