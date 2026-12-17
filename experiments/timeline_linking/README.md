# Linking of sightings and suggested timelines

A photo search returns sightings, one tracklet of one camera each. One vehicle is usually several sightings: the tracker fragments it within a camera, and other cameras see it too. The Timeline tab of the demo therefore offers up to three **suggested timelines**: sets of sightings that the system takes to be one vehicle, ranked for the query. This experiment selects how the sightings of an index are linked into such groups and how the groups are ranked for a query, on S02, with a selection rule fixed before any comparison was computed.

| Question | Section |
|---|---|
| Which linking method, threshold, time gate and group score give the best first suggestion? Which setting does the fixed selection rule choose? | 3 |
| How well do the linkings recover the GT vehicles, independently of any query? | 4 |
| How do the suggestions compare with simple timelines built without linking? | 5 |
| How do the suggestions change with a "Not found" threshold? | 6 |
| What do the suggestions look like for single queries? | 7 |
| Does the rule choose another setting when the queries are scored with the final matching method (cross-camera DBA) and threshold? | 8 |
| How does the selected setting perform on the held-out scenario S05? | 9 |

---

## 1. Summary

All results are on S02 (4 cameras, 145 vehicles, 450 queries, of which 447 have a correct sighting in another camera) unless S05 is named. The primary metric is the mean F1 of the first suggestion over these 447 queries (Section 2.5). Differences are paired, with 95 % intervals from a bootstrap over vehicles; * marks a difference whose interval excludes zero. The protocol and the selection rule (Section 2) were committed before any comparison was computed; the repository history shows this order. Sections 1 to 7 score the queries with cosine similarity; Section 8 repeats the selection with the final scoring of the demo.

**The selection rule chose average linkage at a similarity threshold of 0.70, without a time gate, with the group score `top3_mean`.** The best of the 1,125 settings is average linkage at 0.65 with a 10 s time gate (0.846); the rule's choice is 0.022 below it, with an interval that just includes zero (−0.047 to +0.003), and it is the only candidate without a time gate (Section 3).

| Timeline | F1 of the first suggestion | 95 % interval | Selected − this | 95 % interval | First suggestion majority-correct | Best F1 of the first three | Sightings in the first suggestion |
|---|---:|---|---:|---|---:|---:|---:|
| **Selected: Average linkage, threshold 0.70, no time gate, group score top3_mean** | **0.824** | 0.791–0.857 | — | — | 0.834 | 0.849 | 2.30 |
| Best: Average linkage, threshold 0.65, gap ≤ 10 s, group score top3_mean | 0.846 | 0.814–0.879 |  |  | 0.866 | 0.889 | 2.24 |
| (i) Threshold timeline, τ = 0.64 (tuned on S02) | 0.726 | 0.690–0.762 | +0.098* | +0.072 to +0.126 | 0.707 | 0.726 | 3.46 |
| (ii) Best hit per camera | 0.689 | 0.664–0.716 | +0.134* | +0.102 to +0.167 | 0.689 | 0.689 | 3.00 |
| (iii) First hit (added) | 0.632 | 0.605–0.660 | +0.191* | +0.159 to +0.224 | 0.904 | 0.632 | 1.00 |

The selected setting is tuned on S02 and its S02 score is optimistic: it is the rule's choice among 1,125 settings evaluated on the same queries. Baseline (i) is optimistic as well, since its τ is tuned on the same queries; baselines (ii) and (iii) have no parameter. "Selected − this" is the paired difference of the primary metric.

| Question | Result |
|---|---|
| Method (Section 3) | Average linkage is the best method with and without a time gate. Connected components chain look-alike vehicles together: without a gate its best setting reaches 0.747, 0.099 below the best (interval −0.134 to −0.065), and none of its settings is a candidate. Mutual k-NN with k = 2 or 3 is competitive only with a time gate. |
| Time gate (Sections 3 and 4) | Every method gains from a gate of 10 or 30 s (+0.022 for average linkage, +0.064 for connected components). 96.9 % of the gaps between time-consecutive sightings of one GT vehicle are at most 10 s, so a short gate rarely separates a vehicle while it keeps apart look-alike vehicles seen at other times. The rule nevertheless prefers no gate when S02 cannot separate the two, and here it cannot. |
| Group score (Section 3) | The three group scores differ by at most 0.007 for the selected linking; `top3_mean` is the best of them and the only one among the candidates. Under 19 of 20 other bootstrap seeds the rule chooses the same setting, under one the same linking with `max`. |
| Linking quality (Section 4) | The selected linking puts the labelled sightings of 89 of the 145 vehicles (61 %) into exactly one group without a labelled sighting of another vehicle; B-cubed F1 0.895 (the linking of the best setting: 105 vehicles, 0.928). It attaches 43 of the 143 unlabelled sightings to groups with labelled sightings. |
| Against the baselines (Section 5) | The first suggestion is better than every baseline: +0.098 F1 against the threshold timeline tuned on S02, +0.134 against the best hit per camera, +0.191 against the first hit alone (all significant). Against the first two it gains precision (+0.135 and +0.247) at equal recall; against the first hit it gains recall (+0.383) and loses some precision (−0.076). |
| Threshold (Section 6) | Up to a "Not found" threshold of 0.5 the first suggestions are unchanged. At 0.6, 9 of the 447 queries receive no suggestion (F1 0.816), at 0.7, 47 (0.748). The selected setting stays above every baseline at every threshold from 0.3 to 0.8. |

**Under the final scoring the rule chooses another setting (Section 8).** With the queries scored by cross-camera DBA (k = 3, alpha = 3), the matching method chosen afterwards in `experiments/matching_threshold`, and its threshold 0.78 in the deciding evaluation, the same rule chooses **average linkage at 0.70 with a time gate of 60 s and the group score `max`**; this re-run was planned by the protocol but specified and computed after the matching choice and after the results above (F1 of the first suggestion 0.764 at the threshold 0.78; 0.843 without a cut). Evaluations without a cut and at the demo's threshold 0.74 choose the same setting. The ungated choice above is no longer a candidate (0.825 without a cut, interval of the difference to the best −0.053 to −0.002). This setting replaces it for the demo and for the S05 application (Section 9).

**On S05, applied once (Section 9),** the first suggestion reaches an F1 of 0.570 (0.534–0.602) at the threshold 0.74 of the demo index and is majority-correct for 68.4 % of the 1,776 queries. It is above the threshold timeline (+0.068) and the first hit alone (+0.326) but level with the best hit per camera (+0.002, interval −0.014 to +0.021); the best of the first three suggestions is above every baseline. The linking recovers 21 % of the S05 vehicles exactly (S02: 68 %): it both merges look-alike vehicles (its largest groups chain up to 5 vehicles across up to 18 cameras) and leaves parts of vehicles apart (pairwise precision 0.689, recall 0.695).

**Conclusions**
- **Rule's choice with cosine scores: average linkage, threshold 0.70, no time gate, group score `top3_mean`.** It is written into the S02 index of this experiment (Section 7).
- **Rule's choice with the final scoring: average linkage, threshold 0.70, gap ≤ 60 s, group score `max` (Section 8).** It is the setting of the demo and the setting applied once to the final S05 index (Section 9).
- **Linking is worth it on S02:** the first suggestion has an F1 of 0.824, against at most 0.726 for any timeline built without linking, even one whose threshold is tuned on the same data (with the final scoring: 0.843 against at most 0.742 without a cut). On S05 the gain over the best hit per camera disappears for the first suggestion and remains for the best of the first three (Section 9).
- **A short time gate looks beneficial but is not established on S02.** The best setting of every method uses a gate of 10 or 30 s; for average linkage the gain (+0.022) is within the bootstrap interval, and the rule's preference for no gate decides. With the final scoring the ungated setting falls significantly below the best, and the rule selects a gate of 60 s (Section 8). A camera-pair transit-time gate (Section 9) is the natural next form of gating.

---

## 2. Setup

### 2.1 Hardware and software
| Item | Value |
|---|---|
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 47 GB under WSL2 (Linux 6.18) |
| Environment | uv project in this directory, depending on `vehicle_search` (editable): Python 3.12, NumPy and SciPy of `vehicle_search/uv.lock` |
| Code under test | `vehicle_search.link` (linking), `vehicle_search.suggest` (suggestions), `vehicle_search.search.score` (query scores); `vehicle_search/README.md`, Sections 4.7 and 8 |

The S02 evaluation runs on the CPU only (about 100 s with 8 processes) and imports neither torch nor a model: the index holds one embedding per sighting, and the query embeddings are read from the cache of `experiments/detector_tracker_search`.

### 2.2 Data
- **Index:** the S02 index selected in `experiments/detector_tracker_search` (its Section 1): YOLO26x with class-agnostic NMS at IoU 0.40, BoT-SORT, the default tracklet filter and crops, the fine-tuned SigLIP2-B 384 embedder (10 largest of 30 candidate crops, area-weighted), cosine matching; 4 cameras (c006 to c009), 544 sightings, 401 of them with a GT label (`gt_labels.json` of the index, the rule of `vehicle_search/README.md`, Section 2.7). This combination is final; the linking is computed on it without rebuilding it.
- **Queries:** the 450 fixed photo-search queries of `experiments/detector_tracker_search` (its Section 2.5): one per GT tracklet, the crop of its largest GT box, embedded with the same embedder. Their scores against the sightings are computed with `vehicle_search.search.score()`, so that a change of the matching method of the index changes them in the same way as in the demo.
- **GT:** 145 vehicles. The GT annotates only vehicles seen by two or more cameras, so an unlabelled sighting is a false detection, a fragment too short to take a label, a second track on a labelled vehicle, or a vehicle seen by one camera only.
- **S05 is not used** in any form. It is reserved for a single application of the selected setting to the final index (Section 9).
- **S02's cameras appear in no other scenario,** so camera-pair transit times cannot be learned for S02 from other data; the only time gate evaluated here is a global maximum gap.

### 2.3 Linking candidates
Every linking assigns each sighting to one group, per scenario, from the sighting embeddings and the synchronized times (`vehicle_search.link`, Section 8.1 of its README). The similarity of two sightings is the cosine similarity of their embeddings.

| Factor | Values |
|---|---|
| Method | **connected components** over the similarity threshold (single linkage); **average linkage** (agglomerative, merging while the mean pairwise similarity of two groups is at least the threshold); **mutual k nearest neighbours** (connected components of the edges between mutual k nearest neighbours above the threshold), k ∈ {2, 3, 5} |
| Threshold | 0.20, 0.25, …, 0.90 (15 values) |
| Time gate | none, or a global maximum time gap between directly linked sightings of 10, 30, 60 or 120 s |
| Group score (ranking of the suggestions) | the maximum member score (`max`), the mean of the three highest member scores (`top3_mean`), the mean member score (`mean`) |

- **Constraint, always on:** two sightings of the same camera whose time ranges overlap are different vehicles and never share a group. No constraint applies across cameras: the four cameras of S02 watch one intersection and can see the same vehicle at the same moment.
- **Time gate:** a pair of sightings may be linked directly only if their time ranges are at most the gap apart (0 when they overlap). For average linkage, two groups may merge only if at least one pair between them is allowed. A group may therefore span longer than the gap, but its sightings in time order never leave a hole longer than it. S02 covers about 211 s of synchronized time.
- **Number of settings:** 75 linkings with connected components, 75 with average linkage and 225 with mutual k-NN (375), each with the three group scores: **1,125 settings**.
- The grid was fixed before any similarity between sightings or between queries and sightings of S02 was inspected.

### 2.4 Suggestions
For a query, `vehicle_search.suggest.suggest()` ranks the groups by the group score computed over the query's scores of their sightings, and returns the first three as suggestions (Section 8.3 of the `vehicle_search` README). Sightings outside the camera filter are left out of their group; a group without a remaining sighting is not suggested.

**Threshold semantics (pre-registered):** a group is offered if **at least one** of its sightings scores at or above the threshold, and all its sightings are then shown, including those below it. Of the three admissible choices (every member must pass, at least one member must pass, the group score must pass), this one keeps the purpose of the linking, which is to add sightings that the query photo alone does not find (other viewpoints, small or distant fragments), and it makes the Timeline consistent with the search: there is a suggestion exactly when the search reports at least one sighting, and none when it reports "Not found".

**Threshold in this evaluation:** the threshold of the index manifest, which is `null` (no cut) until the "Not found" threshold is chosen; every query therefore receives suggestions in the primary evaluation. The evaluation takes the threshold as an argument, so that it can be re-run once the threshold is set; Section 6 shows the effect of a threshold as a supplementary analysis.

### 2.5 Evaluation protocols
**Linking quality (query-independent),** on the 401 labelled sightings:

| Metric | Definition |
|---|---|
| Pairwise precision, recall, F1 | Over the pairs of labelled sightings: precision = pairs in one group that show one vehicle ÷ pairs in one group; recall = pairs in one group that show one vehicle ÷ pairs that show one vehicle |
| B-cubed precision, recall, F1 | Per labelled sighting: precision = labelled sightings of its group with its vehicle ÷ labelled sightings of its group; recall = labelled sightings of its group with its vehicle ÷ labelled sightings of its vehicle; averaged over the labelled sightings |
| Vehicles recovered exactly | Share of the GT vehicles with at least one labelled sighting whose labelled sightings are all in one group that holds no labelled sighting of another vehicle |
| Unlabelled sightings attached | Unlabelled sightings in a group that holds at least one labelled sighting (out of 143) |

**Suggestion quality,** with the 450 queries. As in the photo search of `experiments/detector_tracker_search`, the query's own camera is excluded (`exclude_cameras`), so a suggestion consists of sightings in the other cameras, and it is evaluated against the **correct sightings in the other cameras**: the sightings of the other cameras whose GT label is the query's vehicle.

| Metric | Definition |
|---|---|
| Set precision, recall, F1 | precision = correct sightings in the suggestion ÷ its sightings; recall = correct sightings in the suggestion ÷ correct sightings in the other cameras; F1 their harmonic mean (0 when both are 0). Unlabelled sightings count as wrong. |
| Majority correct | The most frequent GT label among the suggestion's labelled sightings is the query's vehicle, and no other vehicle has as many; a suggestion without a labelled sighting is not majority-correct |
| First suggestion | The metrics of the first suggestion; a query without any suggestion scores 0 on all of them |
| Best of the first three | Majority correct if any of the first three suggestions is; precision, recall and F1 of the suggestion with the highest F1 among them (ties: the earlier one) |
| Offered without a correct sighting | For the queries whose vehicle has no correct sighting in the other cameras: the share that receives a suggestion anyway |

- **Primary metric:** the mean F1 of the first suggestion over the queries that have a correct sighting in another camera. In this index, 3 of the 450 queries have none (`experiments/detector_tracker_search`, Section 1); they enter only the last metric of the table.
- **Uncertainty:** 1,000 bootstrap resamples of the 145 vehicles (seed 0), as in `experiments/detector_tracker_search`: a resample draws 145 vehicles with replacement and keeps all queries of each drawn vehicle. All settings and baselines are evaluated on the same resamples, so differences are paired; 95 % percentile intervals; a difference is significant when its interval excludes zero.

**Baselines without linking,** evaluated with the same queries and metrics (each produces one "timeline" per query; best of three equals first):

| Baseline | Timeline |
|---|---|
| (i) Threshold timeline | All sightings of the other cameras with a score at or above τ, with τ ∈ {0.00, 0.01, …, 1.00} chosen to maximise the primary metric on S02 (ties: the higher τ). **Tuned on the evaluation data, so its S02 score is optimistic.** |
| (ii) Best hit per camera | In each other camera, its sighting with the highest score (with an evaluation threshold, only cameras whose best sighting passes it) |
| (iii) First hit (added) | The first sighting of the search alone. Not requested; added as the reference that shows what grouping adds to a single result. |

### 2.6 Selection rule
The rule was written into this section and into `common.py` (`RULE`, `select()`), and committed, before any comparison result was computed.

1. For every one of the 1,125 settings, compute the primary metric. The best setting has the highest value.
2. Candidates: the settings whose 95 % interval of the paired bootstrap difference to the best includes zero (lower bound ≤ 0 ≤ upper bound); the best is one of them.
3. Among the candidates, prefer, in this order:
   - (a) no time gate; if every candidate is gated, the largest maximum gap;
   - (b) connected components, then average linkage, then mutual k-NN;
   - (c) the higher threshold (the more conservative grouping);
   - (d) for mutual k-NN, the smaller k;
   - (e) the group score `max`, then `top3_mean`, then `mean`;
   - (f) the higher primary metric.

Steps (a) without its second clause, (b) up to connected components, and (c) are the preferences set for this experiment; the remaining clauses complete them so that the rule always yields exactly one setting. They follow the same intent: the simpler and more conservative setting wins when S02 cannot separate the settings. `max` is preferred among the group scores because it keeps the first suggestion consistent with the search list: it always contains the first hit.

**The selected setting is tuned on S02, and its S02 score is optimistic.** It is chosen as the best of 1,125 settings on the same queries on which it is reported; Section 9 is the unbiased estimate.

### 2.7 Supplementary analyses (not used for the choice)
- **Precision without unlabelled sightings:** set precision computed over the suggestion's labelled sightings only, because an unlabelled sighting may be a fragment of the right vehicle too short to take a GT label.
- **Effect of a threshold (Section 6):** the primary metric of the selected setting and of the baselines, and the number of the queries without a correct sighting that still receive a suggestion, under evaluation thresholds of 0.3 to 0.8.
- **Observation on the last suggestion metric:** under the pre-registered threshold semantics, whether a query receives a suggestion does not depend on the linking at all (it happens exactly when the search finds a hit), and without a threshold every query receives one. On S02 the metric covers 3 queries. It is reported for completeness; it cannot separate the settings.

### 2.8 Re-run with the final scoring
The evaluation scores every query with `vehicle_search.search.score()`, that is, with the matching method of the index manifest, so that a change of the scoring changes the suggestions as it changes the demo (Section 2.2), and it takes the evaluation threshold from the manifest (Section 2.4). Both were open when Sections 2.1 to 2.7 were committed and have since been fixed by `experiments/matching_threshold`: cross-camera DBA with k = 3 and alpha = 3, and the threshold 0.78 on S02 (its Section 1); the S05 index used by the demo carries 0.74 (its Section 7.5). The S02 analysis is therefore run again. The re-run itself was foreseen by this protocol before any comparison result was computed; the specification below was written after the matching choice and after the results of Sections 3 to 7 were known, and it was committed before the re-run was computed.

| Item | Specification |
|---|---|
| Index | The S02 index of `experiments/matching_threshold` rebuilt with its frozen selection (`S02_yolo26x_nms040_botsort_xcam_dba`: matching `xcam_dba` with k = 3 and alpha = 3, threshold 0.78). Its sightings, embeddings, boxes, thumbnails and GT labels are byte-identical to those of the index of Section 2.2 |
| What changes | Only the query scores, and with them the ranking of the groups, the groups that pass a threshold, and the baselines. Every linking is the same as in Sections 3 and 4, because the linking compares the sighting embeddings by cosine similarity and does not use the matching method |
| What stays | The queries, the grid, the metrics, the bootstrap resamples, the baselines (τ of baseline (i) is tuned again on the new scores, as Section 2.5 prescribes) and the selection rule (Section 2.6, `common.py`) |
| Evaluations | **(A) The threshold of the index manifest, 0.78, as Section 2.4 prescribes; this evaluation decides.** (B) No cut: only the scoring differs from Sections 3 to 7, so it is the direct comparison with them. (C) 0.74, the threshold of the S05 index of the demo. (B) and (C) are supplementary |
| Decision | If the rule's choice under (A) differs from the choice of Section 3, it replaces that choice as the setting of the demo and of the S05 application (Section 9); otherwise the setting stays. Sections 3 to 7 remain the cosine result and are not changed. The S05 application keeps the threshold of its own index manifest (Section 9) |
| Command | `uv run python evaluate.py --rerun xcam_dba` (and `--rerun xcam_dba_nocut`, `--rerun xcam_dba_t074`), writing `results/xcam_dba/` (and `results/xcam_dba_nocut/`, `results/xcam_dba_t074/`) |

Under cross-camera DBA, the near-duplicate of a query in its own camera is mixed into the augmented embeddings of the other-camera sightings of its vehicle (`experiments/matching_threshold`, Section 4.2), so the scores of correct sightings can rise although the query's own camera is excluded from the suggestions. This is part of the scoring as the demo applies it to GT query crops; it is reported with the result, not corrected.

---

## 3. Selection

![Figure 1](results/figures/fig1_selection.png)

*Figure 1. Primary metric (mean F1 of the first suggestion, 447 queries) against the linking threshold, one panel per method, one line per time gate, all with the group score of the rule's choice (`top3_mean`). The ring marks the rule's choice, the star the best setting.*

| Step | Outcome |
|---|---|
| 1. Best setting | Average linkage, threshold 0.65, gap ≤ 10 s, group score top3_mean (0.846) |
| 2. Candidates (interval of the difference to the best includes zero) | 109 of 1125 |
| 3(a) Candidates without a time gate | 1 |
| 3(b) … of them with connected components | 0 |
| Rule's choice | **Average linkage, threshold 0.70, no time gate, group score top3_mean** (0.824) |
| Choice − best | −0.022 (−0.047 to +0.003) |

**How the rule applied.** The best setting is average linkage at 0.65 with a 10 s gate. 109 of the 1,125 settings are not significantly below it: 85 with mutual 2-NN, 21 with average linkage and 3 with mutual 3-NN, all but one with a time gate. Step 3(a) therefore leaves a single setting, average linkage at 0.70 without a gate, and the later preferences do not come into play. Its difference to the best is −0.022 with an interval of −0.047 to +0.003: it is a candidate by a margin of 0.003 at the upper bound.

**Best setting of each method, without and with a time gate:**

| Method | Time gate | Threshold | Group score | F1 of the first suggestion | − best, 95 % interval | Candidate | Precision | Recall | Majority-correct | Best F1 of the first three |
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|
| Connected components | none | 0.75 | max | 0.747 | −0.134 to −0.065 | no | 0.751 | 0.853 | 0.698 | 0.784 |
| Connected components | 10 s | 0.70 | max | 0.811 | −0.061 to −0.011 | no | 0.806 | 0.880 | 0.821 | 0.861 |
| **Average linkage (rule's choice)** | none | 0.70 | top3_mean | **0.824** | −0.047 to +0.003 | yes | 0.827 | 0.891 | 0.834 | 0.849 |
| Average linkage (best) | 10 s | 0.65 | top3_mean | 0.846 | — | yes | 0.840 | 0.903 | 0.866 | 0.889 |
| Mutual 2-NN | none | 0.70 | max | 0.798 | −0.079 to −0.018 | no | 0.802 | 0.851 | 0.796 | 0.845 |
| Mutual 2-NN | 30 s | 0.70 | max | 0.832 | −0.042 to +0.014 | yes | 0.847 | 0.866 | 0.870 | 0.884 |
| Mutual 3-NN | none | 0.75 | top3_mean | 0.753 | −0.129 to −0.058 | no | 0.773 | 0.832 | 0.734 | 0.795 |
| Mutual 3-NN | 10 s | 0.70 | top3_mean | 0.825 | −0.048 to +0.005 | yes | 0.831 | 0.867 | 0.848 | 0.878 |
| Mutual 5-NN | none | 0.75 | top3_mean | 0.758 | −0.124 to −0.053 | no | 0.773 | 0.846 | 0.736 | 0.796 |
| Mutual 5-NN | 10 s | 0.70 | max | 0.813 | −0.060 to −0.009 | no | 0.807 | 0.880 | 0.821 | 0.862 |

"− best, 95 % interval" is the interval of the paired difference to the best setting; a setting is a candidate when it includes zero. Precision, recall and majority-correct refer to the first suggestion.

- **Average linkage leads with and without a gate.** Without a gate, connected components and mutual k-NN reach 0.747 to 0.798, average linkage 0.824: connected components joins every pair above the threshold and so chains look-alike vehicles into one group, which the mean similarity of average linkage avoids. Connected components has no candidate setting at all.
- **Every method gains from a short gate.** The best gated setting of each method is 0.022 (average linkage) to 0.072 (mutual 3-NN) above its best ungated setting; the best gate is 10 s for every method except mutual 2-NN (30 s). Figure 1 shows the gap between the lines of "no time gate" and "gap ≤ 10 s" widening below the optimal threshold: the lower the threshold, the more look-alike pairs a gate has to block.
- **For connected components and average linkage the optimum lies at 0.65 to 0.75**, and the metric falls on both sides: above it, the fragments and cameras of one vehicle stay apart (lower recall); below it, groups absorb other vehicles (lower precision).
- **Mutual k-NN is flat at low thresholds** because the mutual-neighbour condition, not the threshold, then decides the edges; with k = 2 it is the best ungated method at thresholds up to 0.60.

**Group scores for the selected linking:**

| Group score | F1 of the first suggestion | − best, 95 % interval | Candidate | Majority-correct | Best F1 of the first three |
|---|---:|---|---|---:|---:|
| max | 0.817 | −0.056 to −0.003 | no | 0.823 | 0.848 |
| **top3_mean** | **0.824** | −0.047 to +0.003 | yes | 0.834 | 0.849 |
| mean | 0.820 | −0.054 to −0.001 | no | 0.834 | 0.849 |

The group score changes the order of the suggestions, not the groups. The three scores differ by at most 0.007; `max` puts the group of the first search hit first, `top3_mean` and `mean` can prefer a group with several good sightings to a single high one.

**Robustness of the outcome (diagnostic added after the first results).** The rule was re-applied with 20 other bootstrap seeds:

| Rule's choice under bootstrap seeds 1 to 20 | Seeds |
|---|---:|
| Average linkage, threshold 0.70, no time gate, group score top3_mean | 19 |
| Average linkage, threshold 0.70, no time gate, group score max | 1 |

The linking is the same under every seed; under one seed, the `top3_mean` setting falls out of the candidates and the same linking with `max` is chosen. The rule's choice therefore does not hinge on the particular resampling, although its candidacy does depend on an interval bound close to zero.

## 4. Linking quality

![Figure 2](results/figures/fig2_linking_quality.png)

*Figure 2. B-cubed F1 of the linkings on the 401 labelled sightings against the threshold, without a time gate (left) and with the 10 s gate (right).*

| Linking (method, threshold, gate) | Pairwise precision | Pairwise recall | Pairwise F1 | B-cubed precision | B-cubed recall | B-cubed F1 | Vehicles recovered exactly | … without an unlabelled sighting | Unlabelled sightings attached | Groups | Singletons | Groups with several cameras | Largest group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Average linkage, 0.70, gate none (rule's choice)** | 0.761 | 0.827 | 0.792 | 0.900 | 0.890 | 0.895 | 89 (61 %) | 71 | 43 of 143 | 217 | 71 | 136 | 9 |
| Connected components, 0.75, gate none | 0.584 | 0.743 | 0.654 | 0.829 | 0.833 | 0.831 | 62 (43 %) | 53 | 38 of 143 | 232 | 118 | 109 | 17 |
| Connected components, 0.70, gate 10 s | 0.787 | 0.824 | 0.805 | 0.912 | 0.885 | 0.898 | 93 (64 %) | 72 | 41 of 143 | 242 | 103 | 132 | 9 |
| Average linkage, 0.65, gate 10 s | 0.843 | 0.877 | 0.860 | 0.937 | 0.919 | 0.928 | 105 (72 %) | 82 | 36 of 143 | 228 | 76 | 141 | 8 |
| Mutual 2-NN, 0.70, gate none | 0.742 | 0.740 | 0.741 | 0.894 | 0.845 | 0.869 | 82 (57 %) | 67 | 38 of 143 | 250 | 103 | 133 | 7 |
| Mutual 2-NN, 0.70, gate 30 s | 0.852 | 0.785 | 0.817 | 0.938 | 0.874 | 0.905 | 96 (66 %) | 81 | 29 of 143 | 251 | 97 | 142 | 7 |
| Mutual 3-NN, 0.75, gate none | 0.607 | 0.717 | 0.657 | 0.843 | 0.816 | 0.829 | 64 (44 %) | 55 | 35 of 143 | 250 | 132 | 111 | 13 |
| Mutual 3-NN, 0.70, gate 10 s | 0.836 | 0.819 | 0.828 | 0.929 | 0.882 | 0.905 | 96 (66 %) | 77 | 35 of 143 | 252 | 110 | 134 | 7 |
| Mutual 5-NN, 0.75, gate none | 0.606 | 0.743 | 0.667 | 0.844 | 0.833 | 0.838 | 66 (46 %) | 55 | 36 of 143 | 242 | 124 | 111 | 11 |
| Mutual 5-NN, 0.70, gate 10 s | 0.787 | 0.824 | 0.805 | 0.912 | 0.885 | 0.898 | 93 (64 %) | 72 | 40 of 143 | 244 | 105 | 131 | 9 |

The rows are the linkings of the settings of Section 3. All 145 GT vehicles have at least one labelled sighting. "… without an unlabelled sighting" also requires that the vehicle's group holds no unlabelled sighting.

- **The query-independent metrics agree with the suggestion metric.** The linking of the best setting (average linkage, 0.65, 10 s) has the highest pairwise F1 of all 375 linkings (0.860); by B-cubed F1 (0.928) and exactly recovered vehicles (105 of 145) it is second only to the same method at 0.60 with the same gate (0.930 and 106). In the table, the ungated connected components linking is the worst (0.654, 0.831, 62).
- **The selected linking is complete more often than it is pure.** Its pairwise recall (0.827) exceeds its precision (0.761): it joins the pairs of one vehicle well and, in exchange, merges some vehicles. Its largest group has 9 sightings; 71 sightings stay alone.
- **Unlabelled sightings attached:** 29 to 43 of the 143 unlabelled sightings join groups with labelled sightings. Some may show a labelled vehicle without carrying its label, others are other vehicles; the GT cannot tell which (Section 5 reports the precision without them).

**Time gaps within GT vehicles (diagnostic added after the first results):**

| Gaps between time-consecutive sightings of one GT vehicle | ≤ 10 s | ≤ 30 s | ≤ 60 s | ≤ 120 s | Largest gap | Time span of a vehicle (median) | Largest time span |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 96.9 % | 99.6 % | 100.0 % | 100.0 % | 52.2 s | 21.8 s | 120.2 s |

The gap is measured from the latest end of the vehicle's earlier sightings to the start of the next one (0 when they overlap). Almost all sightings of a GT vehicle follow each other within 10 s, and a vehicle is in view of the intersection for 22 s (median). A gate of 10 s therefore blocks very few true links while it blocks every link to a sighting more than 10 s away from the rest of a group.

## 5. Suggestions against the baselines

![Figure 3](results/figures/fig3_baselines.png)

*Figure 3. F1 of the first suggestion and share of majority-correct first suggestions, selected setting and baselines, with 95 % bootstrap intervals over vehicles.*

| Timeline | First: precision | First: recall | First: F1 | First: majority-correct | First: precision without unlabelled | Best of three: precision | Best of three: recall | Best of three: F1 | Best of three: majority-correct | Sightings (first) | Cameras (first) | Offered without a correct sighting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected setting** | 0.827 | 0.891 | 0.824 | 0.834 | 0.881 | 0.856 | 0.917 | 0.849 | 0.868 | 2.30 | 1.92 | 3 of 3 |
| (i) Threshold timeline, τ = 0.64 (tuned on S02) | 0.693 | 0.894 | 0.726 | 0.707 | 0.744 | 0.693 | 0.894 | 0.726 | 0.707 | 3.46 | 2.05 | 3 of 3 |
| (ii) Best hit per camera | 0.580 | 0.898 | 0.689 | 0.689 | 0.647 | 0.580 | 0.898 | 0.689 | 0.689 | 3.00 | 3.00 | 3 of 3 |
| (iii) First hit (added) | 0.904 | 0.508 | 0.632 | 0.904 | 0.904 | 0.904 | 0.508 | 0.632 | 0.904 | 1.00 | 1.00 | 3 of 3 |

Precision, recall, F1 and majority over the 447 queries with a correct sighting in another camera; "precision without unlabelled" counts only the labelled sightings of the suggestion (Section 2.7). The baselines produce one timeline per query, so their best of three equals their first.

| Difference | First: F1 | First: precision | First: recall | First: majority-correct | Best of three: F1 | Best of three: majority-correct |
|---|---|---|---|---|---|---|
| Selected − (i) Threshold timeline, τ = 0.64 (tuned on S02) | +0.098* (+0.072 to +0.126) | +0.135* (+0.105 to +0.167) | −0.003 (−0.030 to +0.024) | +0.128* (+0.087 to +0.170) | +0.124* (+0.097 to +0.154) | +0.161* (+0.119 to +0.207) |
| Selected − (ii) Best hit per camera | +0.134* (+0.102 to +0.167) | +0.247* (+0.211 to +0.284) | −0.007 (−0.040 to +0.026) | +0.145* (+0.076 to +0.210) | +0.160* (+0.129 to +0.190) | +0.179* (+0.110 to +0.251) |
| Selected − (iii) First hit (added) | +0.191* (+0.159 to +0.224) | −0.076* (−0.112 to −0.041) | +0.383* (+0.345 to +0.422) | −0.069* (−0.124 to −0.016) | +0.217* (+0.184 to +0.248) | −0.036 (−0.093 to +0.021) |

- **Linking improves precision without losing recall.** Both baselines that collect several sightings reach the recall of the selected setting (0.894 and 0.898 against 0.891) but with precision 0.693 and 0.580 against 0.827. A score threshold cannot separate a correct sighting that matches the photo poorly from a wrong one that matches it well; the linking can, because it compares sightings with each other.
- **The first hit alone is the most precise and the least complete.** It is the query vehicle in 90.4 % of the queries but finds only half of its correct sightings (recall 0.508). The first suggestion of the selected setting is majority-correct in 83.4 % of the queries (−0.069 against the first hit) and finds 89.1 % of the correct sightings; among the first three suggestions, one is majority-correct in 86.8 % (−0.036, not significant).
- **Part of the remaining imprecision is unlabelled sightings.** Counting only labelled sightings, the precision of the first suggestion is 0.881 instead of 0.827; some unlabelled members may show the query vehicle without carrying its GT label (Section 7, second example).
- **The baselines and the selected setting all offer a suggestion to the 3 queries without a correct sighting**, as they must without a threshold (Section 2.7).

## 6. Effect of a threshold

![Figure 4](results/figures/fig4_threshold.png)

*Figure 4. Primary metric of the selected setting and the baselines against an evaluation ("Not found") threshold; τ of baseline (i) fixed at its S02 value 0.64.*

| Evaluation threshold | Selected: F1 of the first suggestion | Selected: queries with a correct sighting and no suggestion | Selected: queries without a correct sighting offered a suggestion (of 3) | (i) Threshold timeline | (ii) Best hit per camera | (iii) First hit |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.824 | 0 | 3 | 0.726 | 0.689 | 0.632 |
| 0.4 | 0.824 | 0 | 3 | 0.726 | 0.693 | 0.632 |
| 0.5 | 0.824 | 0 | 3 | 0.726 | 0.731 | 0.632 |
| 0.6 | 0.816 | 9 | 3 | 0.726 | 0.784 | 0.627 |
| 0.7 | 0.748 | 47 | 2 | 0.676 | 0.708 | 0.572 |
| 0.8 | 0.498 | 179 | 1 | 0.439 | 0.450 | 0.380 |

Supplementary analysis (Section 2.7); it does not choose the threshold, which is chosen in a separate experiment, and it is not used for the selection.

- **Up to 0.5 the threshold does not change the first suggestion of any of the 450 queries:** each holds a sighting scoring at least 0.5, so it stays first and keeps all its sightings (threshold semantics of Section 2.4); only later suggestions without such a sighting can drop out.
- **Above 0.6, queries lose all suggestions:** 9 of the 447 queries with a correct sighting receive none at 0.6, 47 at 0.7 and 179 at 0.8, and each of them scores 0. The 3 queries without a correct sighting still receive a suggestion up to 0.6.
- **The best hit per camera profits from a moderate threshold** (0.689 without, 0.784 at 0.6), because the threshold removes the cameras where the vehicle does not appear; it stays below the selected setting at every threshold.

## 7. Examples

The selected linking is written into a copy of the S02 index (`cache/indexes/S02_yolo26x_nms040_botsort`, Section 4.7 of the `vehicle_search` README): 544 sightings in 217 groups, 71 of them single sightings, 136 spanning several cameras, the largest with 9 sightings. The three queries below are chosen by a fixed rule (`pick_examples()` in `evaluate.py`), the first query in query order of each kind: a first suggestion that is exactly the correct set, with at least three sightings in at least two cameras; a majority-correct first suggestion that contains a wrong sighting; a query without a correct sighting in another camera; their suggestions are those of `vehicle_search.suggest.suggest()` on that index with the query's camera excluded and no threshold. Sighting ids omit the scenario prefix `S02_`; the score is the similarity to the query photo, the search rank its rank in the photo search.

**A complete first suggestion.** Query of vehicle 98 from c006, 3 correct sightings in other cameras:

| Suggestion | Camera path | Sightings | Cameras | Time span | Mean similarity | Group score | Correct | Sightings (score, search rank, ✓ correct) |
|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | c008 → c007 → c009 | 3 | 3 | 1.3–12.9 s | 0.755 | 0.755 | 3 of 3 | c008_000013 (0.805, rank 1, ✓), c007_000010 (0.795, rank 2, ✓), c009_000076 (0.664, rank 3, ✓) |
| 2 | c009 → c008 | 2 | 2 | 8.7–18.4 s | 0.320 | 0.320 | 0 of 3 | c009_000180 (0.374, rank 5), c008_000100 (0.266, rank 12) |
| 3 | c008 | 1 | 1 | 98.2–99.7 s | 0.313 | 0.313 | 0 of 3 | c008_000327 (0.313, rank 6) |

The first suggestion is exactly the vehicle's other sightings: it passes through c008, c007 and c009 within 13 s, and its third sighting scores only 0.664 against the photo but is joined by the linking.

**A partly wrong first suggestion.** Query of vehicle 103 from c006, 1 correct sighting in another camera:

| Suggestion | Camera path | Sightings | Cameras | Time span | Mean similarity | Group score | Correct | Sightings (score, search rank, ✓ correct) |
|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | c007 → c009 | 2 | 2 | 4.0–17.7 s | 0.781 | 0.781 | 1 of 1 | c007_000018 (0.893, rank 1, ✓), c009_000141 (0.670, rank 2) |
| 2 | c009 | 1 | 1 | 171.3–188.2 s | 0.508 | 0.508 | 0 of 1 | c009_001790 (0.508, rank 3) |
| 3 | c009 | 1 | 1 | 122.6–128.6 s | 0.474 | 0.474 | 0 of 1 | c009_001257 (0.474, rank 6) |

The second sighting of the first suggestion is unlabelled; it starts in c009 while the correct sighting in c007 is still in view and continues it in time, so it may show the same vehicle without carrying its GT label. It counts as wrong under the pre-registered precision and not under the precision without unlabelled sightings.

**A query without a correct sighting in another camera.** Query of vehicle 220 from c007, whose other GT tracklets the index does not contain:

| Suggestion | Camera path | Sightings | Cameras | Time span | Mean similarity | Group score | Correct | Sightings (score, search rank, ✓ correct) |
|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | c006 → c009 → c006 | 3 | 2 | 14.0–102.9 s | 0.797 | 0.797 | 0 of 0 | c006_000155 (0.701, rank 3), c009_000399 (0.810, rank 2), c006_000764 (0.880, rank 1) |
| 2 | c008 | 1 | 1 | 29.9–31.0 s | 0.545 | 0.545 | 0 of 0 | c008_000175 (0.545, rank 5) |
| 3 | c009 → c008 | 2 | 2 | 26.8–50.4 s | 0.545 | 0.545 | 0 of 0 | c009_000534 (0.526, rank 7), c008_000224 (0.563, rank 4) |

Without a threshold, a suggestion is offered anyway. Its first two sightings belong to vehicle 111, and the third, an unlabelled c006 sighting 54 s after the second, is joined only because no time gate applies; a 10 s gate, as in the best setting, would keep it out of this group.

---

## 8. Re-run with the final scoring

The protocol is that of Section 2.8. The re-run was computed after the matching method and the threshold had been chosen in `experiments/matching_threshold` and after the results of Sections 3 to 7 were known; its specification was committed before it was computed. The first execution of (A) stopped while writing its results, because a local variable of the evaluation overwrote the new result directory, after it had printed the rule's outcome; the correction changed no computation, and all three evaluations were then run with it.

![Figure 5](results/xcam_dba/figures/fig1_selection.png)

*Figure 5. As Figure 1, for evaluation (A): queries scored with cross-camera DBA, threshold 0.78, group score of the rule's choice (`max`). The ring marks the rule's choice, the star the best setting.*

| Evaluation | Best setting (F1 of the first suggestion) | Candidates | … without a time gate | Rule's choice (F1 of the first suggestion) | Choice − best, 95 % interval | Same choice under seeds 1 to 20 | Setting of Section 3: F1 | … − best, 95 % interval | … candidate | Queries with a correct sighting and no suggestion |
|---|---|---:|---:|---|---|---:|---:|---|---|---:|
| Section 3: cosine, no cut | Average linkage, threshold 0.65, gap ≤ 10 s, group score top3_mean (0.846) | 109 of 1125 | 1 | Average linkage, threshold 0.70, no time gate, group score top3_mean (0.824) | −0.022 (−0.047 to +0.003) | 19 of 20 | 0.824 | −0.047 to +0.003 | yes | 0 |
| (A) Cross-camera DBA, threshold 0.78 (decides) | Average linkage, threshold 0.70, gap ≤ 10 s, group score max (0.773) | 77 of 1125 | 0 | Average linkage, threshold 0.70, gap ≤ 60 s, group score max (0.764) | −0.009 (−0.025 to +0.006) | 20 of 20 | 0.745 | −0.049 to −0.009 | no | 48 |
| (B) Cross-camera DBA, no cut | Average linkage, threshold 0.65, gap ≤ 10 s, group score max (0.853) | 57 of 1125 | 0 | Average linkage, threshold 0.70, gap ≤ 60 s, group score max (0.843) | −0.010 (−0.031 to +0.011) | 16 of 20 | 0.825 | −0.053 to −0.002 | no | 0 |
| (C) Cross-camera DBA, threshold 0.74 | Average linkage, threshold 0.65, gap ≤ 10 s, group score max (0.814) | 57 of 1125 | 0 | Average linkage, threshold 0.70, gap ≤ 60 s, group score max (0.805) | −0.008 (−0.029 to +0.013) | 17 of 20 | 0.786 | −0.053 to −0.003 | no | 26 |

"Setting of Section 3" is the choice of Section 3 (average linkage, threshold 0.70, no time gate, group score `top3_mean`) within each evaluation; "same choice under seeds 1 to 20" repeats the diagnostic of Section 3. The last column counts the queries with a correct sighting in another camera that receive no suggestion, because none of their searched sightings reaches the threshold; they score 0 under every setting.

**The rule chooses another setting under the final scoring: average linkage at a threshold of 0.70, with a time gate of 60 s and the group score `max`.** It is the choice of all three evaluations, and under (A) it is the choice under every one of the 20 other bootstrap seeds. The linking method and threshold are those of Section 3; the time gate and the group score change. Following the decision of Section 2.8, this setting replaces the choice of Section 3 as the setting of the demo and of the S05 application (Section 9).

- **How the rule applied.** Under (A) the best setting is average linkage at 0.70 with a 10 s gate (0.773). 77 settings are not significantly below it, all gated (38 with 10 s, 37 with 30 s, 2 with 60 s); the choice of Section 3 is not among them (0.745, interval of the difference −0.049 to −0.009), nor is any other ungated setting. Step 3(a) therefore takes the largest gap among the candidates, 60 s: average linkage at 0.70 with the group scores `max` and `top3_mean`, of which step 3(e) prefers `max`. (B) and (C) reach the same setting with 57 candidates each.
- **Why the ungated setting drops out.** Without a gate the selected linking is unchanged, but its first suggestion now scores 0.825 under (B) against 0.824 with cosine, while the best setting, which is gated, rises from 0.846 to 0.853; the difference grows from −0.022 to −0.028, and its interval (−0.053 to −0.002) no longer includes zero. With cosine the ungated choice was a candidate by a margin of 0.003 at the upper bound (Section 3).
- **The group score `max`** is the best group score of the chosen linking in every evaluation (under (A): 0.764 against 0.756 for `top3_mean` and 0.754 for `mean`). With `max`, the first suggestion always holds the first search hit (Section 2.6).
- **The threshold of (A) removes 48 of the 447 queries from the suggestions,** since their best score in the other cameras is below 0.78; this lowers every setting alike and is why the values of (A) are lower than those of (B). The rule's outcome does not depend on it: (A), (B) and (C) choose the same setting.

**Linking quality of the choice** (query-independent, and therefore the same under every scoring; Section 4):

| Linking (method, threshold, gate) | Pairwise precision | Pairwise recall | Pairwise F1 | B-cubed F1 | Vehicles recovered exactly | Unlabelled sightings attached | Groups | Singletons | Groups with several cameras | Largest group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Average linkage, 0.70, gate 60 s (rule's choice under (A)) | 0.822 | 0.837 | 0.830 | 0.915 | 99 (68 %) | 41 of 143 | 227 | 77 | 141 | 12 |
| Average linkage, 0.70, gate none (choice of Section 3) | 0.761 | 0.827 | 0.792 | 0.895 | 89 (61 %) | 43 of 143 | 217 | 71 | 136 | 9 |
| Average linkage, 0.70, gate 10 s (best under (A)) | 0.896 | 0.814 | 0.853 | 0.917 | 100 (69 %) | 33 of 143 | 258 | 110 | 139 | 7 |

The 60 s gate keeps the method and threshold of Section 3 but separates look-alike vehicles seen far apart in time: pairwise precision rises from 0.761 to 0.822 and B-cubed F1 from 0.895 to 0.915, and 99 instead of 89 of the 145 vehicles are recovered exactly. The largest group has 12 sightings instead of 9: the gate changes the sequence of merges of average linkage, so the groups differ beyond the pairs it blocks.

**Evaluation (A), which decides:**

| Timeline | F1 of the first suggestion | 95 % interval | Selected − this | 95 % interval | First suggestion majority-correct | Best F1 of the first three | Sightings in the first suggestion |
|---|---:|---|---:|---|---:|---:|---:|
| **Selected: Average linkage, threshold 0.70, gap ≤ 60 s, group score max** | **0.764** | 0.721–0.806 | — | — | 0.803 | 0.777 | 2.00 |
| Best: Average linkage, threshold 0.70, gap ≤ 10 s, group score max | 0.773 | 0.728–0.815 |  |  | 0.814 | 0.791 | 1.90 |
| (i) Threshold timeline, τ = 0.78 (tuned on S02) | 0.712 | 0.668–0.755 | +0.052* | +0.030 to +0.075 | 0.729 | 0.712 | 2.45 |
| (ii) Best hit per camera | 0.743 | 0.697–0.785 | +0.021 | −0.001 to +0.043 | 0.812 | 0.743 | 1.78 |
| (iii) First hit (added) | 0.581 | 0.546–0.616 | +0.183* | +0.153 to +0.214 | 0.832 | 0.581 | 0.89 |

**Evaluation (B), no cut, the direct comparison with Section 1:**

| Timeline | F1 of the first suggestion | 95 % interval | Selected − this | 95 % interval | First suggestion majority-correct | Best F1 of the first three | Sightings in the first suggestion |
|---|---:|---|---:|---|---:|---:|---:|
| **Selected: Average linkage, threshold 0.70, gap ≤ 60 s, group score max** | **0.843** | 0.811–0.874 | — | — | 0.893 | 0.876 | 2.18 |
| Best: Average linkage, threshold 0.65, gap ≤ 10 s, group score max | 0.853 | 0.824–0.884 |  |  | 0.872 | 0.890 | 2.26 |
| (i) Threshold timeline, τ = 0.74 (tuned on S02) | 0.742 | 0.705–0.780 | +0.101* | +0.073 to +0.130 | 0.716 | 0.742 | 3.03 |
| (ii) Best hit per camera | 0.705 | 0.678–0.732 | +0.138* | +0.108 to +0.168 | 0.725 | 0.705 | 3.00 |
| (iii) First hit (added) | 0.645 | 0.619–0.671 | +0.198* | +0.167 to +0.231 | 0.919 | 0.645 | 1.00 |

- **Under (B), the comparison with the baselines is that of Section 5:** the first suggestion is above every baseline (+0.101, +0.138 and +0.198), with precision 0.857 against 0.716 and 0.594 for the two baselines that collect several sightings, at a recall that does not differ significantly. It is majority-correct for 89.3 % of the queries (cosine, Section 5: 83.4 %).
- **Under (A), the best hit per camera comes close** (+0.021, interval −0.001 to +0.043): the threshold of 0.78 removes the cameras whose best sighting scores below it, which brings the precision of that baseline to the level of the selected setting (difference +0.002), as Section 6 observed for a moderate threshold; from a suggestion it removes nothing once one of its sightings passes. The threshold timeline (+0.052) and the first hit (+0.183) remain significantly below the selected setting.
- **The cross-camera DBA scores contain the near-duplicate of each query** (Section 2.8). Its effect on the separation of present and absent vehicles is known from `experiments/matching_threshold` (Section 4.2); its effect on the ranking of the groups is not measured here.

---

## 9. S05

**Status: applied once,** after the re-run of Section 8 was committed, with the setting it selected (average linkage, threshold 0.70, gap ≤ 60 s, group score `max`) and τ = 0.78 of baseline (i) from its evaluation (A); nothing was selected or changed after the result. The command had been tested beforehand on a copy of the S02 index: it wrote the same linking as Section 7, embedded the 450 S02 queries anew (cosine similarity of at least 0.9999998 with the cached query embeddings of `experiments/detector_tracker_search`), and reproduced every value of the selected setting and of the baselines in Section 5.

```bash
uv run python apply_final.py --index <final S05 index> --checkpoint <fine-tuned checkpoint>.pt
```

The command wrote the selected linking into the final S05 index, the index of the demo (YOLO26x, NMS at IoU 0.40, BoT-SORT, the fine-tuned SigLIP2-B 384 embedder, cross-camera DBA with k = 3 and alpha = 3, threshold 0.74; `experiments/matching_threshold`, Sections 7.1 and 7.5). It then built the S05 queries with the protocol of Section 2.5 (one per GT tracklet, the crop of its largest GT box, embedded with the embedder of the index) and evaluated them as in Sections 4 and 5, with the threshold of the index manifest, 0.74 (`results/s05.json`; 131 s including the query crops and embeddings). The index must have been built with `--gt-labels`; the command first checks the frame count, frame size and frame rate of every camera of the dataset against the index manifest, and it refuses an index whose matching method differs from that of the S02 result it applies.

**Order of the steps (changed after the S05 application).** At the time of the S05 run, the command wrote the linking into the index before it built the queries, so a failure while building them would have left the index with a linking and without a result; the run did not fail. The command now checks the dataset and the query cache (the embedder's checksum, the embedding size, finite unit-length rows, the cameras of the index, one query per GT tracklet) and builds missing queries before it changes the index. The S05 application was not repeated. The new order was tested on a copy of the S02 index of Section 2.8: a dataset path without the videos, a query cache with embeddings of the wrong size and a query cache with one query missing each stopped the command with the index unchanged, and a valid run wrote the selected linking and reproduced the selected setting, the baselines, the paired differences and the linking quality of evaluation (A) (Section 8) exactly.

| Quantity | S02, evaluation (A) | S05 |
|---|---:|---:|
| Threshold (manifest of the index) | 0.78 | 0.74 |
| Queries / with a correct sighting in another camera / vehicles | 450 / 447 / 145 | 1,779 / 1,776 / 337 |
| Sightings / labelled | 544 / 401 | 2,448 / 1,681 |
| F1 of the first suggestion | 0.764 (0.721–0.806) | 0.570 (0.534–0.602) |
| First suggestion majority-correct | 0.803 | 0.684 |
| Best F1 of the first three | 0.777 | 0.641 |
| Selected − the closest baseline (F1 of the first suggestion) | +0.021 (−0.001 to +0.043), (ii) | +0.002 (−0.014 to +0.021), (ii) |

The S02 column is evaluation (A) of Section 8, at the threshold of the S02 index; the S05 column uses the threshold of the S05 index. Intervals: 95 %, bootstrap over the vehicles of the scenario (337 for S05).

**Linking quality** (Section 2.5, on the labelled sightings):

| Scenario | Pairwise precision | Pairwise recall | Pairwise F1 | B-cubed precision | B-cubed recall | B-cubed F1 | Vehicles recovered exactly | … without an unlabelled sighting | Unlabelled sightings attached | Groups | Singletons | Groups with several cameras | Largest group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S02 (selection, Section 8) | 0.822 | 0.837 | 0.830 | 0.934 | 0.897 | 0.915 | 99 of 145 (68 %) | 77 | 41 of 143 | 227 | 77 | 141 | 12 |
| **S05 (held out)** | 0.689 | 0.695 | 0.692 | 0.825 | 0.701 | 0.758 | 72 of 337 (21 %) | 46 | 206 of 767 | 810 | 341 | 365 | 32 |

**Suggestions against the baselines** (τ of baseline (i) fixed on S02; 1,776 queries with a correct sighting in another camera):

| Timeline | First: F1 | 95 % interval | Selected − this | 95 % interval | First: precision | First: recall | First: majority-correct | First: precision without unlabelled | Best of three: F1 | Best of three: majority-correct | Sightings (first) | Cameras (first) | Offered without a correct sighting |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Selected: Average linkage, threshold 0.70, gap ≤ 60 s, group score max** | 0.570 | 0.534–0.602 | — | — | 0.622 | 0.606 | 0.684 | 0.670 | 0.641 | 0.769 | 6.68 | 5.63 | 2 of 3 |
| (i) Threshold timeline, τ = 0.78 (fixed on S02) | 0.502 | 0.472–0.527 | +0.068* | +0.047 to +0.088 | 0.585 | 0.528 | 0.667 | 0.637 | 0.502 | 0.667 | 5.64 | 4.72 | 2 of 3 |
| (ii) Best hit per camera | 0.567 | 0.537–0.591 | +0.002 | −0.014 to +0.021 | 0.608 | 0.611 | 0.702 | 0.670 | 0.567 | 0.702 | 6.21 | 6.21 | 2 of 3 |
| (iii) First hit (added) | 0.244 | 0.228–0.261 | +0.326* | +0.283 to +0.361 | 0.728 | 0.163 | 0.728 | 0.728 | 0.244 | 0.728 | 0.92 | 0.92 | 2 of 3 |

| Difference (S05) | First: F1 | First: precision | First: recall | First: majority-correct | Best of three: F1 | Best of three: majority-correct |
|---|---|---|---|---|---|---|
| Selected − (i) Threshold timeline, τ = 0.78 (fixed on S02) | +0.068* (+0.047 to +0.088) | +0.037* (+0.019 to +0.055) | +0.077* (+0.051 to +0.107) | +0.016 (−0.008 to +0.040) | +0.139* (+0.119 to +0.158) | +0.101* (+0.077 to +0.127) |
| Selected − (ii) Best hit per camera | +0.002 (−0.014 to +0.021) | +0.013 (−0.003 to +0.030) | −0.006 (−0.031 to +0.020) | −0.018 (−0.045 to +0.007) | +0.074* (+0.057 to +0.089) | +0.067* (+0.041 to +0.093) |
| Selected − (iii) First hit (added) | +0.326* (+0.283 to +0.361) | −0.106* (−0.128 to −0.085) | +0.443* (+0.399 to +0.483) | −0.044* (−0.072 to −0.019) | +0.397* (+0.359 to +0.429) | +0.041* (+0.013 to +0.066) |

- **The first suggestion is much weaker on S05 than on S02:** F1 0.570 against 0.764, majority-correct for 68.4 % of the queries against 80.3 %. The S02 value is the rule's choice among 1,125 settings on the same queries and therefore optimistic; S05 also has 19 cameras, 337 vehicles and 2,448 sightings against 4, 145 and 544, and its photo search is weaker (mAP 0.690 against 0.928, `experiments/matching_threshold`, Section 7.3).
- **The linking recovers far fewer vehicles.** B-cubed F1 falls from 0.915 to 0.758 and the vehicles recovered exactly from 68 % to 21 % (72 of 337). Both kinds of error grow: groups join other vehicles (pairwise precision 0.689 against 0.822) and leave parts of a vehicle apart (pairwise recall 0.695 against 0.837). 206 of the 767 unlabelled sightings are attached to groups with labelled sightings.
- **Against the baselines,** the first suggestion is above the threshold timeline (+0.068) and the first hit alone (+0.326), but level with the best hit per camera (+0.002, interval −0.014 to +0.021), as under evaluation (A) on S02. The best of the first three suggestions is above every baseline (+0.074 against the best hit per camera) and majority-correct for 76.9 % of the queries. A vehicle passes many cameras in S05, and at the threshold 0.74 the best hit per camera is a strong timeline: its sightings come from the cameras whose best score passes the threshold.
- **2 of the 3 queries without a correct sighting in another camera receive a suggestion:** under the threshold semantics of Section 2.4, exactly those for which the search, with the query's camera left out, reports a sighting at or above 0.74.

**Diagnostics (added after the S05 result; `s05_diagnostics.py`, `results/s05_diagnostics.json`).** They select, tune and change nothing.

| Scenario | Gaps between time-consecutive sightings of one GT vehicle | ≤ 10 s | ≤ 30 s | ≤ 60 s | ≤ 120 s | Largest gap | Time span of a vehicle (median) | Largest time span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S02 | 256 | 96.9 % | 99.6 % | 100.0 % | 100.0 % | 52.2 s | 21.8 s | 120.2 s |
| S05 | 1,344 | 90.9 % | 98.4 % | 99.6 % | 99.9 % | 123.6 s | 59.2 s | 427.6 s |

| Sightings | Cameras | GT vehicles | Sightings of its most frequent vehicle | Unlabelled sightings |
|---:|---:|---:|---:|---:|
| 32 | 16 | 5 | 10 | 3 |
| 27 | 17 | 2 | 16 | 2 |
| 25 | 18 | 3 | 16 | 0 |
| 22 | 1 | 0 | 0 | 22 |
| 21 | 15 | 3 | 12 | 1 |

The second table describes the five largest groups of the S05 linking.

- **The 60 s gate rarely separates a vehicle on S05:** 99.6 % of the gaps between time-consecutive sightings of one GT vehicle are at most 60 s (the largest is 123.6 s), although a vehicle stays in view of the S05 cameras for 59 s (median) against 22 s on S02. The loss of recall is therefore not mainly an effect of the gate.
- **The largest groups chain look-alike vehicles across many cameras:** four of the five largest hold 21 to 32 sightings of 2 to 5 GT vehicles in 15 to 18 cameras; the fifth holds 22 unlabelled sightings of one camera, which the GT does not annotate (a vehicle seen by one camera only, Section 2.2). The linking threshold of 0.70, chosen on S02, on which the Re-ID checkpoint was also selected, admits such chains in the larger and more varied S05 gallery.

### 9.1 Post-hoc diagnostic on S05: camera-pair travel-time prior (changes no selection)

Unlike those of S02, the cameras of S05 also appear in a training scenario (c016 to c036 in S04, c010 in S03; `vehicle_search/README.md`, Section 4.1), so a time gate on camera-pair travel times can be learned there. This diagnostic was added after the S05 result. It evaluates on S05 the Range prior of `experiments/travel_time`: for every ordered camera pair, the range of travel times (difference of the centre times of one vehicle's GT tracklets) seen in the S04 GT, widened by 10 s + 25 % of the range, with the global window of 148.8 s (99th percentile of the S04 gaps) for the 36 of the 342 ordered S05 camera pairs without an S04 example (all involve c010) and for two sightings of one camera. The prior is the time gate `range` of `vehicle_search.link` with the table `vehicle_search/priors/range_s04.json` (`vehicle_search/README.md`, Section 8.5). The final S05 index is re-linked in memory with the method, threshold and group score of its stored linking and the Range gate in place of `max_gap` 60 s, and evaluated as in Section 9 (the same 1,776 queries, the threshold 0.74 of the index, bootstrap over the 337 vehicles). The third linking applies the same ranges in either direction of travel. The rule of `experiments/travel_time` also changes a second thing: pairs without an S04 range and two sightings of one camera may be linked up to 148.8 s apart, where the stored gate allows 60 s. To separate the two effects, the last two linkings use the Range gate with a window of 60 s, the window of the stored gate, so that only the camera-pair ranges differ from the stored linking. The index is not changed; `range_diagnostic.py` checks first that re-linking with the stored settings reproduces the stored groups and the values of `results/s05.json` exactly.

```bash
uv run python range_diagnostic.py --index <final S05 index>     # -> results/s05_range_diagnostic.json (CPU, under a minute)
```

| Linking (average linkage at 0.70, group score `max`) | Groups | Pairwise precision | Pairwise recall | Pairwise F1 | B-cubed F1 | Vehicles recovered exactly | First suggestion: F1 | 95 % interval | Minus stored | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| Stored: `max_gap` 60 s | 810 | 0.689 | 0.695 | 0.692 | 0.758 | 72 | 0.570 | 0.534–0.602 | — | — |
| Range gate (S04 prior) | 879 | 0.649 | 0.592 | 0.619 | 0.712 | 51 | 0.518 | 0.480–0.549 | −0.052* | −0.073 to −0.031 |
| Range gate without direction | 795 | 0.624 | 0.644 | 0.634 | 0.720 | 49 | 0.539 | 0.505–0.569 | −0.031* | −0.043 to −0.017 |
| Range gate, window 60 s | 957 | 0.732 | 0.584 | 0.650 | 0.733 | 70 | 0.529 | 0.491–0.562 | −0.041* | −0.064 to −0.018 |
| Range gate without direction, window 60 s | 868 | 0.653 | 0.645 | 0.649 | 0.739 | 61 | 0.546 | 0.509–0.576 | −0.024* | −0.038 to −0.010 |

| Time gate | Pairs of sightings in two cameras allowed | Pairs of one GT vehicle in two cameras allowed |
|---|---:|---:|
| `max_gap` 60 s | 35.4 % | 81.6 % |
| Range | 11.3 % | 59.9 % |
| Range without direction | 16.4 % | 73.8 % |
| Range, window 60 s | 9.2 % | 59.8 % |
| Range without direction, window 60 s | 14.3 % | 73.8 % |

The second table counts the pairs that the gate allows to be linked directly (2,784,091 pairs of sightings in two different cameras; 5,086 pairs of two labelled sightings of one GT vehicle). An asterisk marks an interval that excludes zero.

- **On S05 the Range gate lowers both measures.** The F1 of the first suggestion falls from 0.570 to 0.518 and the B-cubed F1 of the linking from 0.758 to 0.712; without direction the losses are smaller (0.539 and 0.720) but still below the stored linking.
- **The camera-pair ranges alone also lower them.** With the window of the stored gate (60 s), the Range gate differs from the stored linking only in the camera-pair ranges, and the F1 of the first suggestion is still lower: 0.529 (−0.041, interval −0.064 to −0.018), and 0.546 without direction (−0.024, −0.038 to −0.010). The B-cubed F1 is 0.733 and 0.739, against 0.758. With this window the ranges raise the pairwise precision from 0.689 to 0.732 but lower the recall from 0.695 to 0.584. The wider window of 148.8 s costs precision (0.649 against 0.732 with the ranges) and gives back little recall (0.592 against 0.584).
- **The gate refuses many pairs of one vehicle.** It allows 11.3 % of the cross-camera pairs, against 35.4 % for the 60 s gate, but only 59.9 % of the same-vehicle pairs, against 81.6 %. The pairwise recall therefore falls from 0.695 to 0.592, and the precision does not rise (0.649 against 0.689) because of the wider window (above). Applied in either direction, the ranges admit more same-vehicle pairs (73.8 %) and more pairs of different vehicles: the recall recovers partly (0.644), the precision falls further (0.624).
- **Probable causes (inferences, not tested here):** most S04 pair ranges rest on few examples (324 of the 572 ordered S04 camera pairs have exactly one, so their range is one value ± 10 s), the S04 cameras record short, staggered windows that bound the travel times S04 can contain, and vehicles travel against the S04 direction on S05 (`experiments/travel_time`, Section 5.1). The sightings of the index are also fragments of predicted tracks, whose centre times differ from those of the whole GT tracklets from which the ranges were learned.
- **Nothing is selected or changed.** The diagnostic uses S05, the held-out scenario of Section 9, after its result; the linking of the index and of the demo stays the setting selected on S02. The demo offers the prior only as a start-up option, off by default (`demo/README.md`, Section 1).
- **The prior cannot be checked on S02:** its cameras (c006 to c009) appear in no other scenario, so no camera-pair travel times can be learned for them (Section 11).

---

## 10. Conclusions

1. **The selection rule chose average linkage at a threshold of 0.70, without a time gate, with the group score `top3_mean`.** Its first suggestion has a mean F1 of 0.824 on S02 and is majority-correct for 83.4 % of the queries; this is an optimistic estimate, since the setting is the rule's choice among 1,125 settings evaluated on the same queries.
2. **Linking helps the timeline.** Without linking, the best timeline is all hits above a score threshold tuned on S02 (0.726); the selected setting is 0.098 above it, and 0.134 and 0.191 above the best hit per camera and the first hit alone. The gain comes from precision: the linking compares sightings with each other, so it keeps a correct sighting that matches the photo poorly and drops a wrong one that matches it well.
3. **Average linkage is the method to use.** It is the best method with and without a time gate; single linkage (connected components) chains look-alike vehicles into large groups and has no setting among the candidates.
4. **A time gate of about 10 s is probably beneficial, but S02 cannot establish it.** The best setting of every method is gated, 96.9 % of the gaps within a GT vehicle are at most 10 s, and the third example shows the kind of error a gate prevents. For the chosen method the gain of the best gated setting (+0.022) is not significant, and the rule's preference for no gate decides. The rule's choice is a candidate by an interval bound of +0.003.
5. **With the final scoring the rule chooses a gated setting: average linkage at 0.70, gap ≤ 60 s, group score `max` (Section 8).** Under cross-camera DBA the ungated setting falls significantly below the best (−0.028 without a cut), no ungated setting remains a candidate, and step 3(a) takes the largest gap among the candidates. All three evaluations of the re-run agree. The gate raises the pairwise precision of the linking from 0.761 to 0.822 at about the same recall. This setting is used by the demo and applied to S05.
6. **On S05 the selected setting generalises only partly (Section 9).** Its first suggestion (F1 0.570) is above the threshold timeline and the first hit, level with the best hit per camera, and the best of three suggestions is above all baselines. The linking recovers 21 % of the vehicles exactly; the 60 s gate is not the cause (99.6 % of the gaps within a GT vehicle are at most 60 s), whereas groups of up to 32 sightings chain look-alike vehicles across up to 18 cameras. A stricter or camera-aware linking would be the next step; it would have to be selected on data other than S05.
7. **The threshold semantics keep the Timeline consistent with the search.** There is a suggestion exactly when the search reports a sighting; up to a threshold of 0.5 the first suggestions do not change at all on S02.

## 11. Limitations

- **The selected setting is tuned on S02.** Its S02 score is optimistic, as is that of baseline (i); the S05 application (Section 9) is the unbiased estimate. S02 is also the scenario on which the Re-ID checkpoint was selected (`experiments/detector_tracker_search`, Section 11), so its similarities are likely higher and better separated than on new footage. The similarity threshold of the linking is the parameter most exposed to this; on S05 the linking at 0.70 both merges and splits more vehicles than on S02 (Section 9).
- **The cosine choice is a candidate by a narrow margin.** Its interval against the best ends at +0.003, and it is the only ungated candidate. Under 20 other bootstrap seeds the same linking was chosen every time, but a smaller or different query set could exclude it, in which case the rule would choose a gated setting. The scores of the final matching method did exclude it (Section 8).
- **The re-run with the final scoring was specified after the results of Sections 3 to 7 were known** (Section 2.8). The re-run itself, the rule and the grid were fixed before; the choice of the deciding evaluation (the manifest's threshold, as Section 2.4 prescribes) was made without its result, and the three evaluations agree, so the outcome does not depend on that choice. The cross-camera DBA scores of GT query crops contain the near-duplicate of the query in its own camera (Section 2.8); a user's photo has no such near-duplicate.
- **The comparison of settings uses one scenario of 4 cameras and 145 vehicles.** Differences of about 0.02 in F1 cannot be separated; "not significantly below the best" means "not distinguishable on S02".
- **S02 cannot test camera-pair gates.** Its cameras appear in no other scenario, so only a global maximum gap was evaluated; the camera-pair travel-time prior was evaluated on S05 only, after its result, as a diagnostic (Section 9.1). All four cameras watch one intersection; where cameras are farther apart, the time between two sightings of one vehicle is longer, and a global gap would separate them. The setting chosen with the final scoring has a gap of 60 s: a vehicle that passes two cameras more than 60 s apart without a sighting in between is split into two groups. On S05 this concerns 0.4 % of the gaps within GT vehicles (Section 9).
- **Unlabelled sightings count as wrong.** The GT annotates only vehicles seen by at least two cameras and labels a tracklet only when it covers enough of the vehicle's annotated frames, so some unlabelled members of a suggestion may show the right vehicle. The precision without unlabelled sightings (0.881 against 0.827) bounds the effect.
- **The "offered without a correct sighting" metric is not informative here.** It covers 3 queries, and without a threshold every query receives a suggestion by construction; under the pre-registered threshold semantics it depends only on the threshold, not on the linking (Section 2.7).
- **The queries are GT crops from the same videos,** cut from the padded GT boxes, as in `experiments/detector_tracker_search`; a user's photo differs. The linking itself does not depend on the queries.
- **Diagnostics added after the first results** (the rule under other bootstrap seeds, the time gaps within GT vehicles, and the choice of examples by `pick_examples()`) explain the results; they changed no result and not the rule.

---

## 12. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment; depends on `vehicle_search` (editable) |
| `common.py` | The grid of settings, the selection rule, the bootstrap weights, paths |
| `evaluate.py` | Linking quality and suggestion quality of every setting, the baselines, the selection rule, the effect of a threshold, the diagnostics, the examples; writes the selected linking into a copy of the index and calls `plot_results.py`. One command re-runs the whole S02 analysis: `uv run python evaluate.py` (with `--threshold` once a "Not found" threshold is set); `--rerun <name>` runs an evaluation of Section 2.8 |
| `apply_final.py` | The single application of the selected setting to the final S05 index (Section 9) |
| `s05_diagnostics.py` | Diagnostics of the S05 application, added after its result: time gaps within GT vehicles, the largest groups (Section 9) |
| `range_diagnostic.py` | Post-hoc diagnostic on S05: the stored linking re-linked in memory with the camera-pair travel-time prior, with and without direction, with the prior's window and with the stored gate's (Section 9.1) |
| `report_tables.py` | Generates every table of this report from the result files; `--check` verifies that each appears verbatim here |
| `plot_results.py` | Figures |
| `results/eval.json` | Aggregate results: the selection and the rule's outcome, the selected and best settings and the best setting of each method with intervals, the baselines and the paired differences, the linking quality of every linking, the effect of a threshold, the diagnostics, the examples, the stored linking |
| `results/settings.json` | Every one of the 1,125 settings: primary metric, interval of the difference to the best, candidate flag, precision, recall, majority-correct and best-of-three F1 |
| `results/per_query.json` | Per-query values of the selected setting and of the baselines |
| `results/figures/` | Figure 1 (`fig1_selection.png`), Figure 2 (`fig2_linking_quality.png`), Figure 3 (`fig3_baselines.png`), Figure 4 (`fig4_threshold.png`) |
| `results/s05.json`, `results/s05_diagnostics.json`, `results/s05_range_diagnostic.json` | The S05 application and its diagnostics (Sections 9 and 9.1) |
| `results/xcam_dba/`, `results/xcam_dba_nocut/`, `results/xcam_dba_t074/` | The evaluations (A), (B) and (C) of the re-run with the final scoring (Section 2.8), each with `eval.json`, `settings.json`, `per_query.json` and `figures/` |

The index with the selected linking (`cache/indexes/S02_yolo26x_nms040_botsort`) and the S05 query embeddings are build outputs under `cache/` and are not committed. The source index and the S02 query embeddings are read from the cache of `experiments/detector_tracker_search` (its `build_indexes.py` and `queries.py`). The re-run of Section 2.8 reads its index from the cache of `experiments/matching_threshold` (its `build_indexes.py --selection`) and writes the copies with the linking it selects to `cache/indexes/xcam_dba/`, `cache/indexes/xcam_dba_nocut/` and `cache/indexes/xcam_dba_t074/`.
