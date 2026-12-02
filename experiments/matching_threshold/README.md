# Matching method and "Not found" threshold of photo search

Photo search ranks the sightings of an index by a score between the embedding of the user's photo and each sighting embedding, and reports "Not found" when no sighting reaches a threshold. The index pipeline (detector, tracker, crops, Re-ID model) is fixed by the earlier experiments; this experiment chooses the two remaining parts of the search on S02: the **matching method** that turns embeddings into scores, and the **threshold** below which the demo reports "Not found". Both are written into the index and applied once to the held-out scenario S05.

| Question | Section |
|---|---|
| Does any matching method that the demo can run beat cosine similarity on S02, and which one does the fixed rule choose? | 3 |
| What does each method do to the separation of present and absent vehicles, on which "Not found" depends? | 3 |
| What does each method cost per query? | 4 |
| Which threshold separates present from absent vehicles, and how well? | 5 |
| How do the frozen method and threshold perform on S05? | 6 |

Sections 1 and 3 to 9 are written after the results. The protocol of Section 2, the selection rule and the threshold rule were committed, together with the code that computes the results, before the first comparison result was computed.

---

## 2. Setup and protocol

### 2.1 Hardware and software
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB (index builds and query embeddings only) |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 47 GB available to WSL2 (Linux 6.18) |
| Environment | uv project in this directory, depending on `vehicle_search` (editable), with the library versions of `experiments/detector_tracker_search` (same `uv.lock` apart from the project name) |

### 2.2 Data and the role of each scenario
- **S02 (selection):** 4 cameras, 145 GT vehicles, 450 GT tracklets. Every choice of this experiment (method, parameters, threshold) is made on S02.
- **S05 (held out):** 19 cameras, 1,779 GT tracklets. Its index is built with the chosen combination before the comparison (Section 6.1 reports its counts and build time, not its accuracy). No S05 search result is computed until `results/selection.json` (method, parameters, threshold) and all S02 results are committed; then S05 is evaluated once, and nothing is selected or changed afterwards. Latency is measured on the S05 sighting embeddings without their labels (Section 2.8).
- **Index configuration (both scenarios):** YOLO26x, class-agnostic NMS at IoU 0.40, BoT-SORT (chosen by `experiments/detector_tracker_search`), the default tracklet filter, 30 candidate crops per tracklet (5 % margin, longest side 512 px), the 10 largest crops with an area-weighted mean, and the fine-tuned SigLIP2-B 384 embedder (SHA-256 `484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8`). This is the configuration of the S02 gallery below.

### 2.3 Photo-search protocol (S02)
The protocol of `experiments/detector_tracker_search` (its README, Section 2.5), unchanged:

| Item | Setting |
|---|---|
| Gallery | The index `S02_yolo26x_nms040_botsort` of that experiment: 544 sightings, 401 with a GT label, 143 without (distractors) |
| Queries | Its 450 fixed GT query crops, one per GT tracklet: the crop of the tracklet's largest GT box (5 % margin, longest side 512 px), embedded with the fine-tuned embedder |
| Ranking | All sightings of the other cameras, by decreasing score; equal scores in index order. The sightings of the query's camera are left out at ranking time |
| Correct sighting | A sighting whose GT label is the query's vehicle; a query whose vehicle has no correct sighting in another camera scores AP = 0, Rank-1 = 0 and Recall@5 = 0 and is never dropped |
| Primary metric | The pre-registered photo-search mAP of that experiment: the AP of a query over all its correct sightings, normalised by the correct sightings that the index contains. The gallery is fixed here, so missed GT tracklets are a constant of every method |
| Also reported | Metric A of that experiment (GT-tracklet-normalised, counts missed GT tracklets), Rank-1, Recall@5 |
| Uncertainty | 1,000 bootstrap resamples of the 145 vehicles (the resamples of that experiment: numpy `default_rng(0)`, multinomial counts); every query weighted by the number of draws of its vehicle; all methods on the same resamples, so differences to cosine are paired; 95 % percentile intervals |

**Reproduction.** With cosine similarity, computed through `vehicle_search.search` (the scoring of the demo), the evaluation reproduces the values of `experiments/detector_tracker_search` for this index exactly: primary mAP 0.91183, metric A 0.80903, Rank-1 0.89778, Recall@5 0.98889, and the AP of every one of the 450 queries under both metrics. This check (`evaluate.py --check-cosine`) is the only S02 result computed before this protocol was committed.

### 2.4 Candidates and the demo constraint
**Constraint.** The demo searches one photo at a time and does not know the photo's camera. A method may use the whole gallery (offline, at index build, or at query time), but never other queries or the query's camera. Every method is therefore implemented in two parts (`matching.py`): an offline part that sees only the sighting embeddings and their cameras, and a query part that sees one query embedding and the result of the offline part. The evaluation scores each query separately.

| Method | Offline part (gallery) | Query part | Grid (written before any result) |
|---|---|---|---|
| Cosine (baseline) | — | dot product of the unit-length embeddings | — |
| Global mean-centering | subtract the gallery mean from every sighting, re-normalise | subtract the gallery mean from the query, re-normalise, dot product | — |
| Camera-mean centering, query camera unknown | subtract `strength` × the mean of its camera from every sighting, re-normalise | subtract `strength` × the global gallery mean, re-normalise, dot product | `strength` ∈ {0, 0.25, 0.5, 0.75, 1} |
| DBA | each sighting := normalised sum of itself and its `k` nearest sightings, weights max(cos, 0)^`alpha` | dot product | `k` ∈ {2, 3, 5} × `alpha` ∈ {1, 3} |
| Cross-camera DBA | as DBA, the `k` neighbours taken from the other cameras of the gallery | dot product | as DBA |
| Camera-mean centering + cross-camera DBA | camera-mean centering, then cross-camera DBA on the centred sightings | subtract `strength` × the global gallery mean, re-normalise, dot product | `strength` ∈ {0, 0.25, 0.5, 0.75, 1} × the DBA grid (30) |
| Alpha query expansion | — | query := normalised sum of itself and its `k` nearest sightings, weights max(cos, 0)^`alpha`; dot product | `k` ∈ {3, 5, 10} × `alpha` ∈ {1, 3} |
| Graph diffusion | symmetric `k`-nearest-neighbour graph of the sightings, cubic cosine kernel, symmetric normalisation | seeds: the `kq` nearest sightings, cubic kernel, L1-normalised; 25 rounds of f ← `alpha` S f + (1 − `alpha`) y | `k` ∈ {5, 10, 25, 50} × `kq` ∈ {5, 25} × `alpha` ∈ {0.5, 0.95} |
| k-reciprocal re-ranking | neighbour lists, k-reciprocal sets (with the half-size expansion) and encodings of the sightings, local expansion over `k2` neighbours | the query's k-reciprocal set against the precomputed lists, its encoding and local expansion, Jaccard distance to every sighting; score = −((1 − `lam`) Jaccard + `lam` × distance normalised by the query's largest distance) | `k1` ∈ {10, 20} × `k2` ∈ {3, 6} × `lam` ∈ {0.3, 0.6} |

- **Source.** The methods and their implementations follow `experiments/matching_postprocessing` (`evaluate.py`, `research_matching.py`), adapted to one query against sighting embeddings; DBA, cross-camera DBA and diffusion give the same scores as its functions (`test_matching.py`). The grids are those of that experiment: its C5 grids for DBA, alpha query expansion and k-reciprocal re-ranking, its camera-mean strengths and its diffusion grid. That experiment kept `k` = 5, `alpha` = 3 fixed for cross-camera DBA and the combination; here they take the DBA grid.
- **The combination** is the best combination of that experiment (camera-mean centering + cross-camera DBA), in the form its own control used when the query camera is unknown: the query loses the global gallery mean instead of its camera's mean.
- **k-reciprocal re-ranking in single-query form.** In the batch algorithm (Zhong et al. 2017) all queries enter one joint neighbour structure, which the constraint excludes, and even with a single query the query enters the neighbour lists of the sightings, so the whole (N + 1) × (N + 1) structure would have to be rebuilt per query. The candidate therefore computes the sightings' lists, reciprocal sets and encodings once on the gallery alone; at query time the query's reciprocal set is found by comparing its distance to each of its `k1` nearest sightings with that sighting's `k1`-th neighbour distance. The only difference to the batch algorithm for one query is that the sightings' sets never contain the query; the two agree whenever the query enters no sighting's neighbour list (tested). The batch form for one query is reported beside as a reference (Section 2.11). The distance is row-normalised as in the original code (each row by its maximum, which leaves the ranking of the row unchanged); `experiments/matching_postprocessing` divides by the column maximum instead.
- **Graph method.** Graph diffusion fits the constraint (the graph is built on the gallery offline, the query only seeds it) and is included; its latency is measured like that of every other method.

**Excluded methods.**

| Method of `experiments/matching_postprocessing` | Reason |
|---|---|
| Camera-mean centering with the query camera known, and its combination with cross-camera DBA | needs the camera of the query |
| Cheb-GR | builds one graph over all queries and all gallery entries together (transductive over the query set); a single-query form would rebuild an (N + 1)-node graph per query |
| k-reciprocal re-ranking in its batch form | uses all queries jointly; replaced by the single-query form above |
| Graph diffusion with fixed `k` = 5, `kq` = 5 | a diagnostic control of that experiment, not a method; its setting is inside the diffusion grid |

### 2.5 Parameters: cross-validation over vehicles
Tuned methods are compared with parameter-free cosine on the same scenario, so their score is estimated by 5-fold cross-validation over vehicles. The 145 vehicles are permuted with numpy `default_rng(2026)` and dealt to folds 0 to 4 in turn (29 vehicles per fold). For each fold, the grid setting with the highest primary mAP over the queries of the other four folds is chosen (ties: the first in grid order), and the queries of the fold are scored with it; the gallery is the same in every fold. The cross-validated per-query values (AP under both metrics, Rank-1, Recall@5, and the decision scores of Section 2.6) are pooled over the folds and are **the method's score**. The setting with the highest primary mAP over all 450 queries (the full-S02 optimum) is reported beside; it is the setting a chosen method is deployed with. The bootstrap intervals treat the cross-validated per-query values as fixed (the cross-validation is not repeated inside each resample).

### 2.6 Separation of present and absent vehicles
A method that reshapes scores can raise mAP and still damage the "Not found" decision, so every method is also evaluated on that decision.

| Item | Definition |
|---|---|
| Decision score | The best score of the query over the gallery, own camera left out, under the method |
| Present | Queries whose vehicle has at least one correct sighting in another camera of the index (447 of 450 with this gallery) |
| Absent (leave-vehicle-out) | For each present query of vehicle v: every sighting labelled v is removed from the gallery, the offline part of the method is recomputed on the reduced gallery (no trace of v remains in it), and the query is scored again. Unlabelled sightings stay in both conditions |
| Missing | Queries whose vehicle has no correct sighting in another camera of the index (3): reported as a third group, not mixed into the curve |
| Separation | AUROC = probability that a present decision score exceeds an absent one, over all pairs of a present and an absent score (ties count one half); intervals from the vehicle resamples, both conditions weighted by the draws of the query's vehicle |

### 2.7 Metrics of a method
Cross-validated primary mAP (the criterion), metric A, Rank-1, Recall@5 and AUROC, each with its interval and its paired difference to cosine; the same for the full-S02 optimum; the result of every grid setting.

### 2.8 Latency
CPU time per query (`latency.py`), on a gallery of the S05 size: the sighting embeddings and cameras of the S05 index (no labels are read and no accuracy is computed); 200 of its sighting embeddings (numpy `default_rng(0)`) serve as queries after 10 warm-up queries; one thread (OpenMP, OpenBLAS and MKL limited to one); the median CPU time (`time.process_time_ns`) of the query part, for every grid setting. The offline part is timed separately and is not counted. The added time of a method is its median minus that of cosine, for the setting it would be deployed with (its full-S02 optimum).

### 2.9 Selection rule (written before any comparison result)
Keep cosine unless a method

- (a) raises the cross-validated primary mAP by at least 0.010, with a 95 % paired-bootstrap interval above zero,
- (b) does not lower Rank-1 significantly (cross-validated; the upper end of the 95 % interval of the paired difference to cosine is not below zero),
- (c) does not lower the present / absent AUROC significantly (cross-validated, same criterion), and
- (d) adds at most 50 ms per query on the CPU (Section 2.8).

Among the methods that pass, take the one with the highest cross-validated mAP. The methods whose paired mAP difference to it has a 95 % interval containing zero count as tied with it; among the tied methods, prefer one without query-time cost (a dot product with a gallery prepared offline: global mean-centering, camera-mean centering, DBA, cross-camera DBA, the combination), then the simpler one, in the order cosine, global mean-centering, camera-mean centering, DBA, cross-camera DBA, camera-mean centering + cross-camera DBA, alpha query expansion, graph diffusion, k-reciprocal re-ranking. The chosen method is deployed with its full-S02-optimum parameters. The rule is implemented in `evaluate.py` (`RULE`).

### 2.10 Threshold rule (written with the selection rule)
Under the chosen method and parameters: the threshold that maximises the balanced accuracy of the found / not-found decision on S02, BA(t) = (found rate on present queries + 1 − false-found rate on absent queries) / 2, where a query is found when its decision score is at or above t. BA is constant between consecutive distinct decision scores; of the maximising intervals the lowest is taken, its midpoint is the threshold, rounded to two decimals. Reported with it: its 95 % interval over the vehicle resamples, the two score distributions, the ROC curve and AUROC with its interval, and, for a range of thresholds, the found rate on present queries, the false-found rate on absent queries, the share of present queries whose top result is correct and at or above the threshold, and the precision and recall of the result lists of the present queries above the threshold (micro-averaged); and the operating points at false-found rates of 5, 10 and 20 % (`threshold.py`).

### 2.11 Supplementary analyses (added to the design; reported beside, never used by the rules)
| Analysis | Why |
|---|---|
| Query-side methods with the query's neighbour search restricted to the other cameras | Each query crop is cut from the videos of the index, so the sighting of its own tracklet is a near-duplicate in the gallery. The primary protocol leaves the own camera out only at ranking time, and a method that does not know the query's camera can use that near-duplicate as a neighbour (alpha query expansion, diffusion seeds, the query's k-reciprocal set). A photo from outside the videos has no such near-duplicate. This variant shows how much of a query-side gain depends on it. |
| k-reciprocal re-ranking in batch form for one query | The batch algorithm with the query entering the sightings' neighbour structure, with the full-S02-optimum setting of the single-query form, to show what the single-query form gives up |

### 2.12 Freezing and the application to S05
1. `results/selection.json` (method, parameters, threshold) is written by `threshold.py` and committed together with all S02 results before any S05 number is computed.
2. `vehicle_search` takes the matching method, its parameters and the threshold from the build configuration (`[matching]`) into the manifest (`matching`, `threshold`), and `search.score()` applies the method through its `MATCHING` registry.
3. The S05 index is rebuilt from its cached stages with the frozen matching and threshold, and the S02 index likewise.
4. S05 is evaluated once with the protocol of Sections 2.3 and 2.6: one query per GT tracklet (1,779), cut and embedded by the same code as the S02 queries; primary mAP, metric A, Rank-1, Recall@5, and the found and false-found rates at the frozen threshold with the same leave-vehicle-out. The values are reported as they are, next to the S02 values. The threshold that would be optimal on S05 is reported only as a diagnostic of how the S02 threshold transfers, and is not used.
