# Matching method and "Not found" threshold of photo search

Photo search ranks the sightings of an index by a score between the embedding of the user's photo and each sighting embedding, and reports "Not found" when no sighting reaches a threshold. The index pipeline (detector, tracker, crops, Re-ID model) is fixed by the earlier experiments; this experiment chooses the two remaining parts of the search on S02: the **matching method** that turns embeddings into scores, and the **threshold** below which the demo reports "Not found". Both are written into the index and applied once to the held-out scenario S05.

| Question | Section |
|---|---|
| Does any matching method that the demo can run beat cosine similarity on S02, and which one does the fixed rule choose? | 3 |
| What does each method do to the separation of present and absent vehicles, on which "Not found" depends? | 3, 4 |
| How much of the result depends on the query crops being cut from the indexed videos? | 4 |
| What does each method cost per query? | 5 |
| Which threshold separates present from absent vehicles, and how well? | 6 |
| How are method and threshold written into the index, how do they perform on S05, and which threshold does the demo index carry? | 7 |

The protocol of Section 2, the selection rule and the threshold rule were committed, together with the code that computes the results, before the first comparison result was computed; the repository history shows this order. Section 2 is unchanged since that commit. Analyses added after the first results are marked as such (Section 4.2).

---

## 1. Summary

All results are on S02 (4 cameras, 145 vehicles, 450 photo-search queries) unless S05 is named. mAP and AUROC are on a 0–1 scale. Differences are paired differences to cosine on the same queries, with 95 % intervals from a bootstrap over vehicles; * marks a difference whose interval excludes zero. The scores of tuned methods are cross-validated over vehicles (Section 2.5).

**The selection rule chose cross-camera DBA with k = 3, alpha = 3, and the threshold rule chose 0.78.** Two methods pass all four criteria of the rule: cross-camera DBA (+0.012 mAP, interval +0.002 to +0.021) and camera-mean centering + cross-camera DBA (+0.016, interval +0.006 to +0.025). The two are tied (−0.003, interval −0.008 to +0.002), neither has a query-time cost, and cross-camera DBA is the simpler one. Every other method fails criterion (a), and three of them also lower the separation of present and absent vehicles significantly.

| Method | mAP | 95 % interval | − cosine | 95 % interval | Metric A | − cosine | Rank-1 | − cosine | Recall@5 | AUROC | − cosine | 95 % interval |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cosine (baseline) | 0.912 | 0.889–0.932 | — | — | 0.809 | — | 0.898 | — | 0.989 | 0.863 | — | — |
| Global mean-centering | 0.912 | 0.889–0.931 | −0.000 | −0.005 to +0.004 | 0.808 | −0.001 | 0.902 | +0.004 | 0.989 | 0.858 | −0.006* | −0.009 to −0.003 |
| Camera-mean centering | 0.911 | 0.888–0.931 | −0.001 | −0.004 to +0.002 | 0.808 | −0.001 | 0.896 | −0.002 | 0.989 | 0.863 | −0.001 | −0.004 to +0.002 |
| DBA | 0.915 | 0.891–0.936 | +0.003 | −0.007 to +0.013 | 0.811 | +0.002 | 0.900 | +0.002 | 0.991 | 0.916 | +0.053* | +0.042 to +0.064 |
| **Cross-camera DBA** | 0.924 | 0.902–0.944 | +0.012* | +0.002 to +0.021 | 0.818 | +0.009* | 0.911 | +0.013 | 0.991 | 0.922 | +0.059* | +0.047 to +0.070 |
| Camera-mean centering + cross-camera DBA | 0.927 | 0.906–0.947 | +0.016* | +0.006 to +0.025 | 0.823 | +0.014* | 0.913 | +0.016* | 0.991 | 0.917 | +0.054* | +0.044 to +0.064 |
| Alpha query expansion | 0.911 | 0.888–0.930 | −0.001 | −0.006 to +0.003 | 0.808 | −0.001 | 0.896 | −0.002 | 0.989 | 0.806 | −0.058* | −0.070 to −0.047 |
| Graph diffusion | 0.909 | 0.885–0.930 | −0.003 | −0.007 to +0.001 | 0.807 | −0.002 | 0.893 | −0.004 | 0.989 | 0.561 | −0.303* | −0.336 to −0.274 |
| k-reciprocal re-ranking | 0.913 | 0.889–0.934 | +0.001 | −0.006 to +0.008 | 0.810 | +0.001 | 0.893 | −0.004 | 0.989 | 0.864 | +0.001 | −0.017 to +0.019 |

Cross-validated values (Section 2.5); "− cosine" is the paired difference. AUROC: present against leave-vehicle-out absent queries (Section 2.6).

| Question | Result |
|---|---|
| Matching method (Section 3) | Only the two methods that augment each sighting with its nearest sightings of other cameras gain more than 0.010 mAP. Plain DBA (+0.003), centering (−0.000 and −0.001), alpha query expansion (−0.001), graph diffusion (−0.003) and single-query k-reciprocal re-ranking (+0.001) change mAP by less than 0.004; Recall@5 is saturated (0.989–0.991) for every method. |
| "Not found" separation (Section 3) | The DBA methods raise the AUROC from 0.863 to 0.916–0.922; alpha query expansion (−0.058), graph diffusion (−0.303) and global mean-centering (−0.006) lower it significantly. Diffusion normalises the seed weights of every query, so an absent vehicle reaches scores as high as a present one. |
| Near-duplicate of the query (Section 4) | The query crops are cut from the indexed videos, so the gallery holds a near-duplicate of each query in its own camera. With the own camera removed from the gallery before each method runs (added after the first results), the ranking gain of cross-camera DBA remains (+0.016, interval +0.005 to +0.026), but its AUROC gain disappears (+0.004, interval −0.001 to +0.008): the improvement of the "Not found" separation comes from the near-duplicate, which cross-camera DBA mixes into the other-camera sightings of the query's vehicle. |
| Cost (Section 5) | Every method adds at most 2.2 ms per query on one CPU thread on a gallery of the S05 size; cross-camera DBA adds 0.27 ms, and its gallery part takes 0.5 s once per index. |
| Threshold (Section 6) | 0.78 (interval 0.759–0.804) maximises the balanced accuracy (0.852): 89.3 % of the present queries are found and 18.8 % of the absent ones are falsely found. Without the near-duplicate the same rule gives 0.74, and at 0.78 only 71.8 % of the present queries are found (balanced accuracy 0.772). |
| S05 (Section 7) | Evaluated once after the selection was committed: mAP 0.690 (0.662–0.714), Rank-1 0.755, AUROC 0.855; at 0.78, 86.3 % of the present queries are found and 35.9 % of the absent ones are falsely found (balanced accuracy 0.752, against 0.852 on S02). The S02 rule applied to S05 would give 0.82 (diagnostic, not used). Diagnostics computed afterwards: against cosine, the ranking gain carries over (+0.026 mAP, +0.023 without the near-duplicate), Rank-1 does not rise (−0.002; −0.022 without the near-duplicate), and the AUROC gain is again the near-duplicate. |

**Conclusions**
- **The frozen selection is cross-camera DBA with k = 3, alpha = 3 and the threshold 0.78** (`results/selection.json`). Its ranking gain on S02 is modest (about one percentage point of mAP) but significant, and it holds without the near-duplicate.
- **The threshold of 0.78 is likely too high for photos from outside the videos.** Its level reflects the near-duplicate of the GT query crops, which cross-camera DBA turns into higher present scores. The demo keeps the threshold slider; values around 0.72–0.74 are what S02 supports without the near-duplicate. The index used by the demo carries 0.74, a decision taken after the S05 evaluation and not part of the pre-registered selection (Section 7.5); on S05 it finds 92.0 % of the present queries and lets 52.3 % of the absent ones through.
- **On S05 the frozen selection keeps its ranking gain but not its threshold.** The false-found rate at 0.78 doubles (35.9 % against 18.8 %) because absent queries meet a gallery four and a half times larger. A single threshold does not transfer between indexes of different size, and the near-duplicate pushes the S02 value in the other direction; the slider of the demo remains necessary.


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

---

## 3. Matching methods on S02

![Figure 1](results/figures/fig1_methods.png)

*Figure 1. Cross-validated differences to cosine with 95 % intervals (dots and bars) and the difference at the full-S02 optimum (orange ticks), for the primary photo-search mAP (dashed line: the minimum gain of the rule), Rank-1 and the present / absent AUROC. Blue: the rule's choice.*

| Method | mAP | 95 % interval | − cosine | 95 % interval | Metric A | − cosine | Rank-1 | − cosine | Recall@5 | AUROC | − cosine | 95 % interval |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cosine (baseline) | 0.912 | 0.889–0.932 | — | — | 0.809 | — | 0.898 | — | 0.989 | 0.863 | — | — |
| Global mean-centering | 0.912 | 0.889–0.931 | −0.000 | −0.005 to +0.004 | 0.808 | −0.001 | 0.902 | +0.004 | 0.989 | 0.858 | −0.006* | −0.009 to −0.003 |
| Camera-mean centering | 0.911 | 0.888–0.931 | −0.001 | −0.004 to +0.002 | 0.808 | −0.001 | 0.896 | −0.002 | 0.989 | 0.863 | −0.001 | −0.004 to +0.002 |
| DBA | 0.915 | 0.891–0.936 | +0.003 | −0.007 to +0.013 | 0.811 | +0.002 | 0.900 | +0.002 | 0.991 | 0.916 | +0.053* | +0.042 to +0.064 |
| **Cross-camera DBA** | 0.924 | 0.902–0.944 | +0.012* | +0.002 to +0.021 | 0.818 | +0.009* | 0.911 | +0.013 | 0.991 | 0.922 | +0.059* | +0.047 to +0.070 |
| Camera-mean centering + cross-camera DBA | 0.927 | 0.906–0.947 | +0.016* | +0.006 to +0.025 | 0.823 | +0.014* | 0.913 | +0.016* | 0.991 | 0.917 | +0.054* | +0.044 to +0.064 |
| Alpha query expansion | 0.911 | 0.888–0.930 | −0.001 | −0.006 to +0.003 | 0.808 | −0.001 | 0.896 | −0.002 | 0.989 | 0.806 | −0.058* | −0.070 to −0.047 |
| Graph diffusion | 0.909 | 0.885–0.930 | −0.003 | −0.007 to +0.001 | 0.807 | −0.002 | 0.893 | −0.004 | 0.989 | 0.561 | −0.303* | −0.336 to −0.274 |
| k-reciprocal re-ranking | 0.913 | 0.889–0.934 | +0.001 | −0.006 to +0.008 | 0.810 | +0.001 | 0.893 | −0.004 | 0.989 | 0.864 | +0.001 | −0.017 to +0.019 |

### 3.1 What the selection rule chose

| Method | (a) mAP − cosine (interval) | (a) | (b) Rank-1 − cosine (interval) | (b) | (c) AUROC − cosine (interval) | (c) | (d) added ms per query | (d) | Passes |
|---|---|---|---|---|---|---|---:|---|---|
| Global mean-centering | −0.000 (−0.005 to +0.004) | **no** | +0.004 (−0.004 to +0.013) | yes | −0.006* (−0.009 to −0.003) | **no** | 0.11 | yes | no |
| Camera-mean centering | −0.001 (−0.004 to +0.002) | **no** | −0.002 (−0.009 to +0.004) | yes | −0.001 (−0.004 to +0.002) | yes | 0.14 | yes | no |
| DBA | +0.003 (−0.007 to +0.013) | **no** | +0.002 (−0.013 to +0.018) | yes | +0.053* (+0.042 to +0.064) | yes | 0.00 | yes | no |
| Cross-camera DBA | +0.012* (+0.002 to +0.021) | yes | +0.013 (−0.002 to +0.030) | yes | +0.059* (+0.047 to +0.070) | yes | 0.27 | yes | yes |
| Camera-mean centering + cross-camera DBA | +0.016* (+0.006 to +0.025) | yes | +0.016* (+0.002 to +0.031) | yes | +0.054* (+0.044 to +0.064) | yes | 0.20 | yes | yes |
| Alpha query expansion | −0.001 (−0.006 to +0.003) | **no** | −0.002 (−0.011 to +0.007) | yes | −0.058* (−0.070 to −0.047) | **no** | 0.98 | yes | no |
| Graph diffusion | −0.003 (−0.007 to +0.001) | **no** | −0.004 (−0.018 to +0.007) | yes | −0.303* (−0.336 to −0.274) | **no** | 2.14 | yes | no |
| k-reciprocal re-ranking | +0.001 (−0.006 to +0.008) | **no** | −0.004 (−0.018 to +0.009) | yes | +0.001 (−0.017 to +0.019) | yes | 0.40 | yes | no |

Criteria of Section 2.9; * marks a difference whose interval excludes zero; "added ms" is the median CPU time per query of the full-S02-optimum setting minus that of cosine (Section 5).

| Method passing (a)–(d) | Cross-validated mAP | − highest | 95 % interval | Tied with the highest | Query-time cost | Simplicity rank (1 = simplest after cosine) | Rule |
|---|---:|---:|---|---|---|---:|---|
| **Cross-camera DBA** | 0.924 | −0.003 | −0.008 to +0.002 | yes | no | 4 | **chosen** |
| Camera-mean centering + cross-camera DBA | 0.927 | — | — | yes | no | 5 |  |

1. Two methods pass all four criteria: cross-camera DBA and camera-mean centering + cross-camera DBA. Every other method fails criterion (a); global mean-centering, alpha query expansion and graph diffusion also fail (c).
2. The combination has the higher cross-validated mAP (0.927); cross-camera DBA is not significantly below it (−0.003, interval −0.008 to +0.002) and counts as tied.
3. Neither has a query-time cost: both only change the sighting embeddings, so a query costs one dot product with the augmented gallery. Cross-camera DBA is the simpler one. **The rule chose cross-camera DBA, deployed with its full-S02 optimum k = 3, alpha = 3** (the setting chosen in four of the five folds; the fifth chose k = 2).

### 3.2 Observations
- **Only cross-camera augmentation of the gallery helps ranking.** Cross-camera DBA replaces each sighting by a weighted sum of itself and its k most similar sightings in other cameras, so the sighting moves toward the appearance of the same vehicle in other views (with k = 3, 58 % of the neighbours of labelled sightings show the same vehicle). Plain DBA, whose neighbours may also come from the sighting's own camera (22 % of them at k = 2), gains only +0.003; the reason for the difference was not analysed. The order (cross-camera DBA above DBA, the combination highest) is the one `experiments/matching_postprocessing` found on GT tracklets.
- **The gain is small.** At +0.012 (cross-validated) and +0.016 (full-S02 optimum), cross-camera DBA moves mAP from 0.912 to about 0.924–0.928; Rank-1 rises by 0.013 (not significant). Metric A, which counts missed GT tracklets, rises by +0.009* for cross-camera DBA and +0.014* for the combination.
- **Selecting a grid setting on the same scenario inflates the score.** The full-S02 optimum lies above the cross-validated value for every tuned method (cross-camera DBA +0.016 against +0.012, camera-mean centering +0.003 against −0.001); the rule therefore uses the cross-validated value.
- **Query-side methods do not help ranking.** Alpha query expansion (−0.001), graph diffusion (−0.003) and single-query k-reciprocal re-ranking (+0.001) are within noise of cosine. The setting chosen for alpha query expansion and k-reciprocal re-ranking was the same in all folds.
- **Methods that reshape the query's scores damage "Not found".** Alpha query expansion lowers the AUROC by 0.058 and graph diffusion by 0.303. Diffusion scores are seed weights normalised to a sum of one for every query, so the best score of a query reflects how its weight is distributed rather than how similar it is to any sighting, and an absent vehicle reaches scores as high as a present one (AUROC 0.561). Query expansion pulls the query toward its nearest sightings, which for an absent vehicle are sightings of other vehicles. Global mean-centering lowers the AUROC slightly (−0.006*).
- **The DBA methods raise the AUROC strongly (+0.053 to +0.059).** Section 4.2 shows that this rise depends on the near-duplicate of the query in the gallery.

| Method | Full-S02 optimum | mAP | − cosine | Metric A | Rank-1 | − cosine | AUROC | − cosine | Setting chosen in each cross-validation fold | Grid size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Cosine (baseline) | — | 0.912 | — | 0.809 | 0.898 | — | 0.863 | — | — | 1 |
| Global mean-centering | — | 0.912 | −0.000 | 0.808 | 0.902 | +0.004 | 0.858 | −0.006* | — | 1 |
| Camera-mean centering | strength = 1 | 0.915 | +0.003 | 0.811 | 0.907 | +0.009 | 0.862 | −0.001 | strength = 0.75; strength = 1; strength = 1; strength = 0.25; strength = 1 | 5 |
| DBA | k = 2, alpha = 3 | 0.918 | +0.006 | 0.813 | 0.907 | +0.009 | 0.920 | +0.057* | k = 2, alpha = 3; k = 2, alpha = 3; k = 5, alpha = 3; k = 2, alpha = 3; k = 2, alpha = 3 | 6 |
| Cross-camera DBA | k = 3, alpha = 3 | 0.928 | +0.016* | 0.820 | 0.913 | +0.016 | 0.923 | +0.059* | k = 3, alpha = 3; k = 3, alpha = 3; k = 3, alpha = 3; k = 2, alpha = 3; k = 3, alpha = 3 | 6 |
| Camera-mean centering + cross-camera DBA | strength = 1, k = 2, alpha = 3 | 0.931 | +0.019* | 0.826 | 0.920 | +0.022* | 0.917 | +0.054* | strength = 1, k = 2, alpha = 3; strength = 0.5, k = 3, alpha = 3; strength = 1, k = 2, alpha = 3; strength = 0.25, k = 2, alpha = 3; strength = 1, k = 2, alpha = 3 | 30 |
| Alpha query expansion | k = 3, alpha = 3 | 0.911 | −0.001 | 0.808 | 0.896 | −0.002 | 0.806 | −0.058* | all folds | 6 |
| Graph diffusion | k = 50, kq = 5, alpha = 0.5, rounds = 25 | 0.911 | −0.001 | 0.809 | 0.900 | +0.002 | 0.544 | −0.319* | k = 5, kq = 5, alpha = 0.5, rounds = 25; k = 50, kq = 5, alpha = 0.5, rounds = 25; k = 50, kq = 5, alpha = 0.5, rounds = 25; k = 50, kq = 5, alpha = 0.5, rounds = 25; k = 50, kq = 5, alpha = 0.5, rounds = 25 | 16 |
| k-reciprocal re-ranking | k1 = 10, k2 = 3, lam = 0.6 | 0.913 | +0.001 | 0.810 | 0.893 | −0.004 | 0.864 | +0.001 | all folds | 8 |

Full-S02 optimum: the grid setting with the highest primary mAP over all 450 queries, with its values on all queries (not cross-validated); the last but one column lists the settings that the cross-validation chose in folds 0 to 4.

---

## 4. Supplementary analyses

### 4.1 Query-side neighbour search and the batch form of k-reciprocal re-ranking (pre-registered as supplementary)

| Method | Query neighbour search | Parameters | mAP | − cosine | 95 % interval | Rank-1 | − cosine | AUROC | − cosine |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| Alpha query expansion | primary protocol | cross-validated | 0.911 | −0.001 | −0.006 to +0.003 | 0.896 | −0.002 | 0.806 | −0.058* |
| Alpha query expansion | own camera excluded from the query's neighbours | cross-validated | 0.912 | +0.000 | −0.008 to +0.008 | 0.891 | −0.007 | 0.846 | −0.017* |
| Graph diffusion | primary protocol | cross-validated | 0.909 | −0.003 | −0.007 to +0.001 | 0.893 | −0.004 | 0.561 | −0.303* |
| Graph diffusion | own camera excluded from the query's neighbours | cross-validated | 0.912 | +0.000 | −0.002 to +0.003 | 0.900 | +0.002 | 0.774 | −0.089* |
| k-reciprocal re-ranking | primary protocol | cross-validated | 0.913 | +0.001 | −0.006 to +0.008 | 0.893 | −0.004 | 0.864 | +0.001 |
| k-reciprocal re-ranking | own camera excluded from the query's neighbours | cross-validated | 0.916 | +0.004 | −0.005 to +0.012 | 0.902 | +0.004 | 0.842 | −0.021* |
| k-reciprocal re-ranking, batch form for one query | primary protocol | k1 = 10, k2 = 3, lam = 0.6 | 0.913 | +0.002 | −0.007 to +0.009 | 0.898 | +0.000 | 0.881 | +0.018* |
| k-reciprocal re-ranking, batch form for one query | own camera excluded from the query's neighbours | k1 = 10, k2 = 3, lam = 0.6 | 0.916 | +0.004 | −0.004 to +0.011 | 0.898 | +0.000 | 0.853 | −0.011 |

The rows of the single-query methods are cross-validated; the batch form of k-reciprocal re-ranking uses the full-S02 optimum of the single-query form (k1 = 10, k2 = 3, lam = 0.6), whose own full-S02 values are mAP 0.913 and AUROC 0.864 (Section 3, last table).

- **Restricting the query's neighbour search to the other cameras** leaves the mAP of the three query-side methods within 0.004 of cosine and reduces the damage of alpha query expansion and graph diffusion to the AUROC to less than a third (−0.017 and −0.089 instead of −0.058 and −0.303), so part of that damage came from the near-duplicate in the query's own camera; single-query k-reciprocal re-ranking, neutral in the primary protocol (+0.001), lowers the AUROC by 0.021 in this variant.
- **The single-query form of k-reciprocal re-ranking gives up little ranking accuracy.** The batch form, in which the query also enters the sightings' neighbour lists, reaches mAP 0.913 (+0.002) against 0.913 (+0.001) for the single-query form with the same setting; it raises the AUROC by 0.018, the single-query form by 0.001. Neither form passes criterion (a).

### 4.2 Own camera removed from the gallery (added after the first results)

**Why.** Each query is the crop of the largest GT box of a GT tracklet, cut from the videos that the index is built from, so the gallery holds the sighting of the query's own tracklet: a near-duplicate of the query. The protocol leaves the query's camera out only at ranking time, but a method that mixes sightings before ranking can carry the near-duplicate into the sightings it ranks. Cross-camera DBA does exactly this: the other-camera sightings of the query's vehicle take the own-camera sighting, which is very similar to them, as a neighbour. A photo from outside the videos has no near-duplicate. This analysis was defined after the comparison results and changes neither rule nor outcome.

**How.** For a query from camera c, the gallery is the sightings of the other cameras only, and the method's offline part is computed on that gallery (absent condition: also without the query's vehicle). Folds, parameter selection, metrics and resamples are those of Section 2 (`own_camera.py`, `results/own_camera_removed.json`). Cosine is unaffected: its scores of the other cameras do not depend on the rest of the gallery.

| Method | mAP − cosine, primary protocol | mAP − cosine, own camera removed | 95 % interval | Rank-1 − cosine, own camera removed | AUROC, primary protocol | AUROC, own camera removed | − cosine | 95 % interval |
|---|---:|---:|---|---:|---:|---:|---:|---|
| Global mean-centering | −0.000 | −0.000 | −0.005 to +0.004 | +0.004 | 0.858 | 0.858 | −0.006* | −0.009 to −0.003 |
| Camera-mean centering | −0.001 | −0.002 | −0.006 to +0.002 | +0.000 | 0.863 | 0.862 | −0.002 | −0.005 to +0.001 |
| DBA | +0.003 | +0.004 | −0.005 to +0.011 | −0.002 | 0.916 | 0.867 | +0.003 | −0.002 to +0.009 |
| Cross-camera DBA | +0.012* | +0.016* | +0.005 to +0.026 | +0.009 | 0.922 | 0.867 | +0.004 | −0.001 to +0.008 |
| Camera-mean centering + cross-camera DBA | +0.016* | +0.014* | +0.004 to +0.024 | +0.004 | 0.917 | 0.868 | +0.004 | −0.001 to +0.010 |
| Alpha query expansion | −0.001 | +0.000 | −0.008 to +0.008 | −0.007 | 0.806 | 0.846 | −0.017* | −0.026 to −0.010 |
| Graph diffusion | −0.003 | −0.004* | −0.008 to −0.000 | +0.000 | 0.561 | 0.663 | −0.200* | −0.222 to −0.177 |
| k-reciprocal re-ranking | +0.001 | −0.005 | −0.014 to +0.004 | −0.009 | 0.864 | 0.812 | −0.052* | −0.068 to −0.035 |

Cross-validated values; "− cosine" and its interval refer to the setting with the own camera removed.

| Setting | Method | Threshold of the S02 rule | 95 % interval | Balanced accuracy at it | AUROC | Median decision score, present / absent | At the frozen threshold 0.78: found / false-found / balanced accuracy |
|---|---|---:|---|---:|---:|---:|---:|
| Primary protocol (registered) | Cross-camera DBA | 0.78 | 0.759–0.804 | 0.852 | 0.923 | 0.878 / 0.649 | 89.3 % / 18.8 % / 0.852 |
| Own camera removed | Cross-camera DBA | 0.74 | 0.695–0.772 | 0.791 | 0.865 | 0.828 / 0.639 | 71.8 % / 17.4 % / 0.772 |
| Primary protocol and own camera removed (identical) | Cosine (baseline) | 0.72 | 0.691–0.769 | 0.794 | 0.863 | 0.822 / 0.638 | 69.4 % / 14.8 % / 0.773 |

The thresholds of the last two rows are what the threshold rule of Section 2.10 gives in that setting; the last column applies the frozen threshold of Section 6.

- **The ranking gain of cross-camera DBA does not depend on the near-duplicate.** Without the own camera, cross-camera DBA gains +0.016 (interval +0.005 to +0.026) and the combination +0.014; both would still pass criterion (a).
- **The gain in present / absent separation does.** Without the own camera, the AUROC of the three DBA methods falls from 0.916–0.922 to 0.867–0.868, against 0.863 for cosine (differences +0.003 to +0.004, not significant). The median decision score of present queries under cross-camera DBA drops from 0.878 to 0.828, while that of absent queries hardly moves (0.649 to 0.639): in the registered protocol the near-duplicate raises the best score of present queries and not of absent ones, whose vehicle is removed with all its sightings.
- **The threshold follows.** Without the near-duplicate, the threshold rule gives 0.74 (interval 0.695–0.772) for cross-camera DBA and 0.72 for cosine. At the frozen 0.78, cross-camera DBA finds 71.8 % of the present queries instead of 89.3 %, with a balanced accuracy of 0.772, practically that of cosine at 0.78 (0.773).

---

## 5. Latency

| Method | CPU ms per query (full-S02 optimum) | 90th percentile | Added to cosine | Range over the grid (median) | Offline part (s) | Offline part, largest over the grid (s) |
|---|---:|---:|---:|---:|---:|---:|
| Cosine (baseline) | 0.36 | 0.41 | +0.00 | 0.36–0.36 | 0.00 | 0.00 |
| Global mean-centering | 0.47 | 0.58 | +0.11 | 0.47–0.47 | 0.04 | 0.04 |
| Camera-mean centering | 0.50 | 0.60 | +0.14 | 0.43–0.58 | 0.01 | 0.02 |
| DBA | 0.36 | 0.53 | +0.00 | 0.36–0.52 | 0.47 | 0.58 |
| Cross-camera DBA | 0.63 | 0.85 | +0.27 | 0.49–0.68 | 0.53 | 0.53 |
| Camera-mean centering + cross-camera DBA | 0.56 | 0.74 | +0.20 | 0.41–0.75 | 0.58 | 0.64 |
| Alpha query expansion | 1.34 | 1.71 | +0.98 | 1.21–1.36 | 0.00 | 0.00 |
| Graph diffusion | 2.50 | 2.71 | +2.14 | 1.17–2.70 | 0.39 | 0.64 |
| k-reciprocal re-ranking | 0.76 | 1.12 | +0.40 | 0.75–1.14 | 0.59 | 0.81 |

Median CPU time per query (one thread, `time.process_time_ns`) of the query part on the S05 sighting embeddings (2,448 sightings, 768 dimensions), 200 queries after 10 warm-up queries (Section 2.8); the offline part runs once per index and is not counted. "Added to cosine" is the quantity of criterion (d).

- **Every method is far below the limit of 50 ms.** The largest addition is 2.1 ms (graph diffusion); cross-camera DBA adds 0.27 ms, because it scores against an augmented gallery in double precision.
- **The offline parts take at most 0.8 s** for a gallery of the S05 size, so they can run when the index is loaded (Section 7.2).
- The single-query form of k-reciprocal re-ranking takes 0.8 ms per query. Its batch form for one query rebuilds the neighbour structure of all sightings per query and was not timed on the S05 gallery; on the 544 sightings of S02 it took about 0.12 s per query.

---

## 6. The "Not found" threshold (S02)

| Quantity (S02) | Value |
|---|---:|
| Threshold (rule: maximal balanced accuracy, rounded) | **0.78** |
| Unrounded optimum; 95 % interval over vehicle resamples | 0.7801; 0.759–0.804 |
| Balanced accuracy at the threshold (maximum before rounding) | 0.852 (0.852) |
| Found rate, present queries | 89.3 % (399 of 447) |
| False-found rate, absent queries (leave-vehicle-out) | 18.8 % (84 of 447) |
| Present queries whose top result is correct and at or above the threshold | 83.2 % |
| Precision / recall of the result lists of present queries | 64.0 % / 80.4 % |
| Sightings at or above the threshold per present query | 2.45 |
| Missing queries found (no correct sighting in another camera) | 2 of 3 |
| AUROC, present against absent (95 % interval) | 0.923 (0.901–0.943) |
| Median decision score, present / absent | 0.878 / 0.649 |

Cross-camera DBA with k = 3, alpha = 3. Present: 447 queries whose vehicle has a correct sighting in another camera; absent: the same 447 queries with every sighting of their vehicle removed (leave-vehicle-out); missing: the 3 queries whose vehicle has no correct sighting in another camera (Section 2.6).

![Figure 2](results/figures/fig2_scores.png)

*Figure 2. Left: decision scores (best score over the other cameras) of present and absent queries under cross-camera DBA on S02, the three missing queries (ticks), the frozen threshold, and, dotted, the present scores with the own camera removed from the gallery (Section 4.2). Right: ROC curve of the found / not-found decision on S02 (solid) and S05 (dashed, Section 7.3), with the operating points at 0.78.*

| Threshold | Found (present) | False-found (absent) | Balanced accuracy | Top result correct and above | Precision | Recall | Sightings above per present query |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 100.0 % | 98.0 % | 0.510 | 91.9 % | 11.5 % | 99.5 % | 16.81 |
| 0.50 | 100.0 % | 93.7 % | 0.531 | 91.9 % | 17.1 % | 99.3 % | 11.35 |
| 0.55 | 100.0 % | 85.5 % | 0.573 | 91.9 % | 24.2 % | 98.4 % | 7.93 |
| 0.60 | 99.6 % | 69.4 % | 0.651 | 91.7 % | 33.7 % | 97.1 % | 5.62 |
| 0.65 | 99.3 % | 49.7 % | 0.748 | 91.5 % | 42.2 % | 96.0 % | 4.43 |
| 0.70 | 96.9 % | 35.6 % | 0.806 | 89.9 % | 49.4 % | 92.7 % | 3.66 |
| 0.75 | 94.0 % | 26.4 % | 0.838 | 87.5 % | 58.0 % | 86.3 % | 2.90 |
| **0.78 (chosen)** | 89.3 % | 18.8 % | 0.852 | 83.2 % | 64.0 % | 80.4 % | 2.45 |
| 0.80 | 84.3 % | 15.2 % | 0.846 | 78.5 % | 66.4 % | 75.0 % | 2.20 |
| 0.85 | 66.9 % | 7.6 % | 0.796 | 63.3 % | 76.7 % | 56.6 % | 1.44 |
| 0.90 | 37.4 % | 1.3 % | 0.680 | 35.3 % | 82.3 % | 31.0 % | 0.73 |
| 0.95 | 5.1 % | 0.0 % | 0.526 | 5.1 % | 90.2 % | 4.2 % | 0.09 |
| 1.00 | 0.0 % | 0.0 % | 0.500 | 0.0 % | — | 0.0 % | 0.00 |
| 0.867 (false-found ≤ 5 %) | 57.5 % | 4.9 % | 0.763 | 54.6 % | 79.0 % | 47.9 % | 1.18 |
| 0.836 (false-found ≤ 10 %) | 73.2 % | 9.8 % | 0.817 | 68.5 % | 73.4 % | 62.5 % | 1.66 |
| 0.778 (false-found ≤ 20 %) | 89.7 % | 19.9 % | 0.849 | 83.7 % | 63.3 % | 80.8 % | 2.49 |

Found and false-found rates, balanced accuracy, the share of present queries whose top result is correct and at or above the threshold, and the precision and recall of the result lists of the present queries (micro-averaged over their sightings at or above the threshold, Section 2.10), on a grid of thresholds, at the chosen threshold and at the three operating points.

![Figure 3](results/figures/fig3_threshold.png)

*Figure 3. Found rate, false-found rate and balanced accuracy against the threshold, S02 solid and S05 dashed (Section 7.3); grey band: 95 % interval of the S02 threshold.*

- **The threshold is 0.78** (unrounded 0.780, interval 0.759–0.804 over vehicle resamples). Balanced accuracy is flat around it: it stays within 0.01 of its maximum between 0.765 and 0.805.
- **At 0.78, one present query in nine is reported "Not found", and one absent query in five is reported "found".** The result list of a present query holds 2.45 sightings on average, 64 % of them correct, and covers 80 % of the vehicle's correct sightings; 83.2 % of the present queries have a correct sighting first.
- **Stricter operating points cost found queries quickly.** A false-found rate of at most 10 % needs a threshold of 0.836 and finds 73.2 % of the present queries; at most 5 % needs 0.867 and finds 57.5 %.
- **Two of the three missing queries are reported found.** Their best sightings score 0.93 and 0.86 and carry no GT label; in one case it is a long sighting in the camera where the vehicle's other GT tracklet lies (c006 for vehicle 220), which very likely shows the vehicle without having received its label. The evaluation cannot decide whether such results are false alarms.
- **The threshold is a property of the protocol as much as of the method** (Section 4.2): without the near-duplicate of the query the same rule gives 0.74, and photos from outside the videos are likely to score lower still.

---

## 7. The selection in the index, and S05

### 7.1 The S05 index of the chosen combination

The S05 index was built once with the configuration of Section 2.2 and GT labels (`build_indexes.py`), before the comparison; its search accuracy was not computed until the selection was frozen. The YOLO26x detections of all 19 cameras were read from the stage cache of `vehicle_search`, whose key matched; every later stage was computed. The stage keys after detection equal those of the S02 gallery, which was built with the same configuration.

| Index | Raw tracks | Tracklets | Sightings | Sightings with a GT label | GT tracklets covered | GT vehicles with a labelled sighting |
|---|---:|---:|---:|---:|---:|---:|
| S05, YOLO26x + NMS 0.40 + BoT-SORT, fine-tuned embedder | 4,269 | 2,448 | 2,448 | 1,681 | 1,625 of 1,779 (91.3 %) | 337 of 337 |

A GT tracklet is covered when a sighting of its camera carries its vehicle's label. Every tracklet had at least one valid candidate crop, so tracklets and sightings coincide.

| Build | Detection | Tracking | Tracklet filter | Crops | Embedding | Index | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| S05, first build | cached | 57.0 | 0.6 | 94.9 | 414.5 | 4.2 | 572.3 |
| S05, rebuilt with the selection | cached | cached | cached | cached | cached | 3.2 | 4.3 |
| S02, rebuilt with the selection | cached | cached | cached | cached | cached | 1.8 | 2.8 |
| S05, rebuilt with the demo threshold 0.74 (Section 7.5) | cached | cached | cached | cached | cached | 4.7 | 5.9 |

Wall time in seconds (`results/builds.json`), model loading included. The S05 embedding stage embedded 69,986 candidate crops at about 169 crops per second, JPEG decoding included; the GPU ran at a median SM clock of 1,170 MHz and up to 84 °C. The original YOLO26x detection of S05 took 834.5 s (`vehicle_search/README.md`, Section 6.2).

### 7.2 Method and threshold in the index

`vehicle_search` takes the matching method, its parameters and the threshold from the `[matching]` section of the build configuration into the manifest (`matching`, `threshold`); `load_index()` and the configuration check accept a method only with exactly its parameters and valid values. Cross-camera DBA is the method `xcam_dba` (`k`, `alpha`) of `search.MATCHING`: the augmented sighting embeddings are computed from `embeddings.npy` when the index is loaded (0.5 s for S05) and kept with the loaded index, so the index format stays version 1, no file is added, and indexes built before still load. The search remains exact (every sighting is scored) and deterministic. `vehicle_search/README.md` (Sections 3, 4.2, 4.6 and 7.4) describes the method and the validation.

Both indexes were rebuilt with `results/selection.json` (`build_indexes.py --selection`): every stage was read from the cache, and only the index itself was written again (table of Section 7.1: 4.3 s for S05, 2.8 s for S02). Their manifests hold `{"method": "xcam_dba", "params": {"k": 3, "alpha": 3}}` and the threshold 0.78, and record the commit of the frozen selection with no uncommitted change. After the S05 evaluation, the S05 index was rebuilt once more with the threshold 0.74 for the demo (Section 7.5).

| Check on the rebuilt S02 index (`check_index.py`) | Result |
|---|---:|
| Largest difference between the scores of `search.score()` and of `matching.py` | 3.0e-08 |
| Queries with the same AP as in the comparison | 450 of 450 |
| Primary mAP through the demo's scoring / in the comparison | 0.92805 / 0.92805 |
| Queries with the same found / not-found decision at 0.78 | 450 of 450 |
| `search_embedding()` with the manifest's threshold reports found exactly when the decision score reaches it | yes |

The rebuilt S02 index, scored through `vehicle_search.search` as the demo scores it, reproduces the comparison: the scores differ from those of `matching.py` only by float32 rounding, and no query's AP or found / not-found decision changes.

### 7.3 S05, evaluated once

The S05 queries were cut and embedded by `queries.py`, which reproduces the 450 S02 query crops and embeddings of `experiments/detector_tracker_search` bit for bit (`results/queries_S02_check.json`): one query per GT tracklet, 1,779 queries of 337 vehicles. `evaluate_s05.py` refuses to run unless `results/selection.json`, `results/comparison.json` and `results/threshold.json` are committed and unchanged and the index holds the frozen selection; it was run once, after the commit that froze the selection, and its output was committed before any further analysis.

| Quantity | S02 (selection) | S05 (held out, evaluated once) |
|---|---:|---:|
| Primary photo-search mAP | 0.928 (0.907–0.947) | 0.690 (0.662–0.714) |
| Metric A | 0.820 (0.789–0.850) | 0.639 (0.611–0.662) |
| Rank-1 | 0.913 (0.880–0.940) | 0.755 (0.721–0.783) |
| Recall@5 | 0.991 (0.981–0.998) | 0.917 (0.898–0.932) |
| AUROC, present against absent | 0.923 (0.901–0.943) | 0.855 (0.834–0.874) |
| Found rate at 0.78 (present) | 89.3 % | 86.3 % (83.9 %–88.1 %) |
| False-found rate at 0.78 (absent) | 18.8 % | 35.9 % (31.4 %–40.4 %) |
| Balanced accuracy at the threshold | 0.852 | 0.752 |
| Top result correct and at or above the threshold | 83.2 % | 69.4 % |
| Precision / recall of the result lists above the threshold | 64.0 % / 80.4 % | 62.7 % / 57.3 % |
| Queries: total / present / missing | 450 / 447 / 3 | 1,779 / 1,776 / 3 |
| Missing queries found at the threshold | 2 of 3 | 2 of 3 |
| Median decision score, present / absent | 0.878 / 0.649 | 0.882 / 0.745 |
| Threshold of the S02 rule applied to S05 (diagnostic, not used) | 0.78 | 0.82 (balanced accuracy 0.785) |

S02 values: the deployed setting (k = 3, alpha = 3) on all 450 queries, i.e. the full-S02 values of Section 3 and the threshold results of Section 6. Intervals in parentheses: 95 % over vehicle resamples (337 vehicles for S05). Present / absent / missing as in Section 2.6; the scores come from `vehicle_search.search.score()` on the S05 index, which agree with `matching.py` to 3 × 10⁻⁸.

- **Search accuracy is much lower on S05** (mAP 0.690 against 0.928, Rank-1 0.755 against 0.913). S05 has 19 cameras, 337 vehicles and 2,448 sightings against 4, 145 and 544, and the Re-ID checkpoint was selected on S02.
- **The found rate transfers, the false-found rate does not.** At 0.78, 86.3 % of the present S05 queries are found (S02: 89.3 %), but 35.9 % of the absent ones are falsely found (S02: 18.8 %). The median decision score of present queries is the same (0.882 against 0.878); that of absent queries rises from 0.649 to 0.745, because the best score of an absent query is the maximum over a gallery four and a half times larger, with more vehicles that resemble the query. The threshold that the S02 rule would choose on S05 is 0.82 (diagnostic, not used).
- **Result lists above the threshold** keep their precision (62.7 % against 64.0 %) but find a smaller share of the vehicle's correct sightings (57.3 % against 80.4 %), and 69.4 % of the present queries have a correct sighting first and at or above the threshold.
- Two of the three S05 queries without a correct sighting in another camera are reported found, as on S02.

### 7.4 Diagnostics on S05 (added after the S05 evaluation)

The registered S05 evaluation measures only the frozen selection. Two diagnostics were computed after it, and its output was committed first (`s05_diagnostics.py`, `results/s05_diagnostics.json`); they select, tune and change nothing: the same protocol with cosine similarity, and the frozen method with the query's own camera removed from the gallery before its offline part, as in Section 4.2.

| Quantity (S05) | Cross-camera DBA (frozen, registered protocol) | Cosine (diagnostic) | Frozen − cosine | 95 % interval | Cross-camera DBA, own camera removed (diagnostic) | − cosine | 95 % interval |
|---|---:|---:|---:|---|---:|---:|---|
| Primary photo-search mAP | 0.690 | 0.664 | +0.026* | +0.017 to +0.036 | 0.687 | +0.023* | +0.015 to +0.031 |
| Metric A | 0.639 | 0.616 | +0.023* | +0.015 to +0.033 | 0.636 | +0.020* | +0.013 to +0.028 |
| Rank-1 | 0.755 | 0.757 | −0.002 | −0.018 to +0.014 | 0.735 | −0.022* | −0.037 to −0.006 |
| Recall@5 | 0.917 | 0.903 | +0.014* | +0.004 to +0.026 | 0.911 | +0.008 | −0.003 to +0.019 |
| AUROC, present against absent | 0.855 | 0.785 | +0.070* | +0.063 to +0.079 | 0.786 | +0.001 | −0.003 to +0.006 |
| Found / false-found at 0.78 | 86.3 % / 35.9 % | 70.6 % / 27.9 % |  |  | 74.6 % / 33.0 % |  |  |
| Balanced accuracy at 0.78 | 0.752 | 0.713 |  |  | 0.708 |  |  |
| Threshold of the S02 rule applied to S05 (balanced accuracy) | 0.82 (0.785) | 0.79 (0.715) |  |  | 0.81 (0.718) |  |  |

Paired differences to cosine on S05, 95 % intervals over the 337 vehicles; cosine is unaffected by removing the own camera.

- **The ranking gain carries over to S05.** Cross-camera DBA raises mAP by 0.026 over cosine (interval +0.017 to +0.036), and by 0.023 with the own camera removed.
- **Rank-1 does not rise.** It is unchanged in the registered protocol (−0.002) and falls by 0.022 (interval −0.037 to −0.006) without the near-duplicate: the gain lies in the lower ranks (Recall@5 +0.014), and for a photo without a near-duplicate the first result is slightly less often correct.
- **The separation gain is again the near-duplicate.** The AUROC rises by 0.070 in the registered protocol and by 0.001 without the own camera, where cross-camera DBA and cosine have the same balanced accuracy at 0.78 (0.708 and 0.713).

### 7.5 Threshold of the demo index (decision taken after the S05 evaluation)

**This is not part of the pre-registered selection.** After the S05 evaluation, the threshold of the index used by the demo was set to 0.74. `results/selection.json` still holds 0.78, which remains the outcome of the pre-registered threshold rule reported in Sections 6 and 7.3. The reason for the change: the near-duplicate of each query in its own camera inflates the decision scores of present queries under cross-camera DBA (Section 4.2), so the pre-registered threshold is too high for photos without such a near-duplicate; 0.74 is the value of the same rule on S02 with the own camera removed from the gallery first. The S05 index was rebuilt from its cached stages with this threshold, method and parameters unchanged (`build_indexes.py --threshold 0.74`; table of Section 7.1), so `evaluate_s05.py`, which checks the frozen threshold, no longer accepts it; the evaluation of Section 7.3 was made with the index holding 0.78, and rebuilding the index with `build_indexes.py --scenario S05 --selection results/selection.json`, without `--threshold`, restores that index.

| Scenario | Setting | At 0.78 (pre-registered): found / false-found / balanced accuracy | At 0.74 (demo index): found / false-found / balanced accuracy | Present (= absent) queries |
|---|---|---:|---:|---:|
| S02 | registered protocol | 89.3 % / 18.8 % / 0.852 | 94.2 % / 28.0 % / 0.831 | 447 |
| S02 | own camera removed from the gallery | 71.8 % / 17.4 % / 0.772 | 83.4 % / 26.0 % / 0.787 | 447 |
| S05 | registered protocol | 86.3 % / 35.9 % / 0.752 | 92.0 % / 52.3 % / 0.698 | 1,776 |
| S05 | own camera removed from the gallery | 74.6 % / 33.0 % / 0.708 | 84.7 % / 49.7 % / 0.675 | 1,776 |

Rates of the frozen method (cross-camera DBA, k = 3, alpha = 3) at both thresholds, computed from the decision scores of Sections 4.2, 6, 7.3 and 7.4 (`demo_threshold.py`, `results/demo_threshold.json`); these are fixed values, and nothing is selected. Present and absent queries as in Section 2.6.

- **At 0.74 the demo finds more present vehicles and raises more false alarms.** On S05, 92.0 % of the present queries are found instead of 86.3 % (84.7 % instead of 74.6 % without the near-duplicate), but 52.3 % of the absent queries reach the threshold instead of 35.9 % (49.7 % instead of 33.0 % without the near-duplicate): the S05 gallery is four and a half times larger than that of S02 (Section 7.3).
- **Balanced accuracy.** On S02 without the near-duplicate, 0.74 is the optimum of the rule by construction (0.787 against 0.772 at 0.78); on S05 the balanced accuracy is lower at 0.74 than at 0.78 in both settings.
- **The slider stays.** The threshold is the starting value of the demo's slider; "Not found" is reported when no sighting reaches the slider's value, and the user can move it (`demo/README.md`).

---

## 8. Conclusions

1. **The selection rule chose cross-camera DBA with k = 3, alpha = 3,** tied with camera-mean centering + cross-camera DBA and simpler. It passes the rule with a cross-validated gain of +0.012 mAP (interval +0.002 to +0.021), a margin close to the minimum of 0.010.
2. **Its ranking gain is real.** It holds without the near-duplicate of the query on S02 (+0.016) and carries over to S05 (+0.026 against cosine, +0.023 without the near-duplicate). It lies mostly in the lower ranks: Rank-1 does not rise significantly on S02 (+0.013) and not at all on S05 (−0.002), and without the near-duplicate it falls on S05 (−0.022).
3. **Its gain in the separation of present and absent vehicles is an artefact of the protocol.** The query crops are cut from the indexed videos, and cross-camera DBA mixes the query's near-duplicate into the other-camera sightings of its vehicle. Without the near-duplicate the AUROC equals that of cosine on S02 and S05. Criterion (c) of the rule only requires that the separation is not damaged, which holds either way.
4. **Query-side and graph methods are not suited to photo search here.** Alpha query expansion, graph diffusion and k-reciprocal re-ranking bring no ranking gain, and the first two damage the "Not found" decision (diffusion severely, because its scores are normalised per query).
5. **The threshold of 0.78 is a protocol-specific value.** Without the near-duplicate the S02 rule gives 0.74; on the larger S05 gallery it gives 0.82, and at 0.78 a third of the absent S05 queries are falsely found. The threshold is written into the index as chosen, but the demo needs the slider, and a threshold for photos from outside the videos would have to be set on such photos. The index used by the demo carries 0.74 instead, a decision taken after the S05 evaluation (Section 7.5).
6. **The method and the threshold are in the index.** `vehicle_search` carries them from the build configuration into the manifest, applies cross-camera DBA through its matching registry with the index format unchanged, and the rebuilt S02 index reproduces the comparison exactly.

---

## 9. Limitations

- **S02 is small.** 4 cameras and 145 vehicles give wide intervals; the gain of cross-camera DBA (+0.012, interval +0.002 to +0.021) barely clears the minimum of the rule, and the two passing methods cannot be separated.
- **The Re-ID checkpoint was selected on S02.** Its S02 scores are optimistic for every method alike; the comparison between methods shares this bias, but absolute S02 values, and the threshold, are not those of new footage.
- **The queries are GT crops of the indexed videos.** Each query has a near-duplicate in its own camera. The registered protocol leaves that camera out only at ranking time, so a method that mixes sightings before ranking can use the near-duplicate. Section 4.2 shows that this inflates the "Not found" separation and the threshold of the chosen method; a photo from outside the videos would differ further in resolution, angle and lighting, and its scores would likely be lower. **The threshold of 0.78 is therefore an upper estimate; the demo keeps the slider.** The index used by the demo carries 0.74 (Section 7.5), set after the S05 evaluation; on S05 it lets about half of the absent queries through.
- **The threshold depends on the size of the gallery.** The best score of an absent query is a maximum over the gallery, so it rises with the number of sightings: on S05 (2,448 sightings) the false-found rate at 0.78 is 35.9 %, against 18.8 % on S02 (544 sightings).
- **The S05 diagnostics were not registered.** The cosine reference and the own-camera variant on S05 (Section 7.4) were defined after the S05 evaluation; they explain its result and were not used for any choice.
- **The absent condition is simulated.** Removing a vehicle's labelled sightings leaves its unlabelled sightings (fragments, tracks that did not receive a label) in the gallery, so some "absent" queries can still find their vehicle and count as false-found; conversely, the GT annotates only vehicles seen by two or more cameras, so a vehicle that is truly absent from all cameras is never tested.
- **The query crops are cut from padded GT boxes,** while the sightings are cut from tracker boxes (the crop-style difference noted in `experiments/detector_tracker_search`).
- **Cross-validation folds share the gallery.** The parameters are chosen on the queries of other vehicles, but the gallery, and with it the gallery-side transform, is the same in every fold; the bootstrap intervals treat the cross-validated per-query values as fixed.
- **Grids are small and were taken over from `experiments/matching_postprocessing`.** A wider grid could change the optimum of a tuned method; the cross-validated score would be correspondingly less optimistic than the full-S02 optimum.
- **The single-query form of k-reciprocal re-ranking differs from the batch algorithm.** The sightings' neighbour sets never contain the query; on S02 the batch form gains at most 0.002 mAP more (Section 4.1).
- **Latency was measured on one CPU thread of a shared machine** with other processes running; the differences between methods (0.0 to 2.1 ms) are far below the limit, so the outcome of criterion (d) does not depend on this.

---

## 10. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment; depends on `vehicle_search` (editable) |
| `common.py` | Paths, the build configuration of the chosen combination, JSON output |
| `build_indexes.py` | Builds an index of the chosen combination with GT labels and records the wall time per stage, the GPU state and the index counts in `results/builds.json`; refuses to recompute cached detections; `--selection` writes the selection into the manifest, `--threshold` replaces its threshold |
| `queries.py` | Photo-search query crops of a scenario, cut and embedded as the S02 queries of `experiments/detector_tracker_search`; `--check` compares a new S02 run with them |
| `matching.py` | The matching methods in single-query form (offline gallery part, query part) |
| `test_matching.py` | Tests of `matching.py` against the implementations of `experiments/matching_postprocessing` and of `vehicle_search`, and between the two forms of k-reciprocal re-ranking |
| `latency.py` | CPU time per query of every method and grid setting on the S05 sighting embeddings |
| `evaluate.py` | The comparison on S02: metrics, leave-vehicle-out separation, cross-validation, bootstrap, the selection rule, the supplementary analyses of Section 4.1 |
| `own_camera.py` | The analysis of Section 4.2 (added after the first results) |
| `threshold.py` | The threshold rule, the threshold tables and `results/selection.json` |
| `evaluate_s05.py` | The single S05 evaluation of the frozen selection; refuses to run unless the selection and the S02 results are committed |
| `report_tables.py` | Generates every table of this report from the result files; `--check` verifies that each appears verbatim here |
| `plot_results.py` | Figures |
| `results/comparison.json` | Per method: every grid setting, cross-validated and full-S02-optimum results with intervals and paired differences, the rule's criteria; the outcome; the reproduction check of cosine; the supplementary analyses of Section 4.1 |
| `results/per_query.json` | Per-query values (AP, metric A, Rank-1, Recall@5, present and absent decision scores) of every method, cross-validated and at the full-S02 optimum |
| `results/latency.json` | CPU time per query and of the offline part, per method and grid setting |
| `results/own_camera_removed.json` | Section 4.2 |
| `results/threshold.json` | Threshold, interval, distributions, ROC curve, threshold grid and operating points |
| `results/selection.json` | The frozen selection: method, parameters, threshold |
| `results/builds.json` | Build records of the S05 index and of the rebuilt indexes |
| `results/queries_S02_check.json` | The S02 query crops and embeddings re-created by `queries.py`, compared with those of `experiments/detector_tracker_search` |
| `check_index.py`, `results/index_check_S02.json` | The rebuilt S02 index scored through `vehicle_search.search`, compared with the comparison (Section 7.2) |
| `results/queries_S05.json` | S05 query crops: counts, sizes, embedder |
| `results/s05.json`, `results/per_query_s05.json` | The single S05 evaluation of the frozen selection, and its per-query values |
| `s05_diagnostics.py`, `results/s05_diagnostics.json` | The diagnostics of Section 7.4 (added after the S05 evaluation) |
| `demo_threshold.py`, `results/demo_threshold.json` | Found and false-found rates at the threshold of the demo index (0.74) and at 0.78 (Section 7.5) |
| `results/figures/` | Figure 1 (`fig1_methods.png`), Figure 2 (`fig2_scores.png`), Figure 3 (`fig3_threshold.png`) |

The indexes, the query embeddings and the stage caches are build outputs under `cache/` (or outside the repository) and are not committed.
