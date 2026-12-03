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
| How is the cross-check of the sample labels by a person prepared? | 6 |
| How do suggested timelines fail? | 7 |

The protocol of Section 2, the label sheet (`labels.py`) and the sampling code (`sample.py`) were committed before any case of the sample was drawn or looked at and before any result of Part 1 was computed; the repository history shows this order. Only two counts were taken while the label sheet was designed: the number of Top-1 errors (433) and how many of them rank an unlabelled sighting first (202).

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

**Labelling.** Each case is labelled from its image alone, in case id order, and the labels are written to `results/labels_agent.csv` with a short note. The summary of the labels is computed only after all 60 cases are labelled; no label is changed afterwards. The sample labels were assigned by an AI model, not by a person; no person has checked them until the cross-check of Section 6 is done.

**Statistics.** The share of each primary cause and of each value of each field among the labelled cases, with 95 % Wilson intervals. The intervals treat the cases as independent draws; they ignore the finite-population correction (60 of 433 cases) and the dependence between queries of the same vehicle. Representative cases for the report figure: for each primary cause, the first three cases in case id order (no selection by eye).

### 2.6 Cross-check by a person (prepared; its size is chosen later)

- **Order:** `results/crosscheck_order.csv` lists the 60 cases in a random order (numpy `default_rng(4711).permutation`), so that the first n cases are a simple random subset for any n.
- **Sheet and page:** `results/labels_human.csv` has the columns of `results/labels_agent.csv`, with the identification columns filled and every label empty, in the order of the cross-check. `crosscheck.html` (generated by `crosscheck_page.py`, self-contained, no network) shows the cases in that order with their images and without the sample labels, lets the person fill the fields, keeps the entries in the browser, and exports the sheet as CSV.
- **Agreement:** `agreement.py` reads both sheets, uses only the cases that the person labelled, and reports per field the percent agreement and Cohen's kappa with a bootstrap interval over the cases, and the confusion table of the primary cause. It works for any number of labelled cases and refuses case ids that do not match.

Sections 3 onwards are added with the results.
