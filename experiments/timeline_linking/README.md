# Linking of sightings and suggested timelines

A photo search returns sightings, one tracklet of one camera each. One vehicle is usually several sightings: the tracker fragments it within a camera, and other cameras see it too. The Timeline tab of the demo therefore offers up to three **suggested timelines**: sets of sightings that the system takes to be one vehicle, ranked for the query. This experiment selects how the sightings of an index are linked into such groups and how the groups are ranked for a query, on S02, with a selection rule fixed before any comparison was computed.

| Question | Section |
|---|---|
| Which linking method, threshold, time gate and group score give the best first suggestion? Which setting does the fixed selection rule choose? | 3 |
| How well do the linkings recover the GT vehicles, independently of any query? | 4 |
| How do the suggestions compare with simple timelines built without linking? | 5 |
| How do the suggestions change with a "Not found" threshold? | 6 |
| What do the suggestions look like for single queries? | 7 |
| How does the selected setting perform on the held-out scenario S05? | 8 (pending) |

---

## 1. Summary

*Pending: written after the evaluation (Sections 3 to 7).*

---

## 2. Setup

### 2.1 Hardware and software
| Item | Value |
|---|---|
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 47 GB under WSL2 (Linux 6.18) |
| Environment | uv project in this directory, depending on `vehicle_search` (editable): Python 3.12, NumPy and SciPy of `vehicle_search/uv.lock` |
| Code under test | `vehicle_search.link` (linking), `vehicle_search.suggest` (suggestions), `vehicle_search.search.score` (query scores); `vehicle_search/README.md`, Sections 4.7 and 8 |

The S02 evaluation runs on the CPU only and imports neither torch nor a model: the index holds one embedding per sighting, and the query embeddings are read from the cache of `experiments/detector_tracker_search`.

### 2.2 Data
- **Index:** the S02 index selected in `experiments/detector_tracker_search` (its Section 1): YOLO26x with class-agnostic NMS at IoU 0.40, BoT-SORT, the default tracklet filter and crops, the fine-tuned SigLIP2-B 384 embedder (10 largest of 30 candidate crops, area-weighted), cosine matching; 4 cameras (c006 to c009), 544 sightings, 401 of them with a GT label (`gt_labels.json` of the index, the rule of `vehicle_search/README.md`, Section 2.7). This combination is final; the linking is computed on it without rebuilding it.
- **Queries:** the 450 fixed photo-search queries of `experiments/detector_tracker_search` (its Section 2.5): one per GT tracklet, the crop of its largest GT box, embedded with the same embedder. Their scores against the sightings are computed with `vehicle_search.search.score()`, so that a change of the matching method of the index changes them in the same way as in the demo.
- **GT:** 145 vehicles. The GT annotates only vehicles seen by two or more cameras, so an unlabelled sighting is a false detection, a fragment too short to take a label, a second track on a labelled vehicle, or a vehicle seen by one camera only.
- **S05 is not used** in any form. It is reserved for a single application of the selected setting to the final index (Section 8).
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

**The selected setting is tuned on S02, and its S02 score is optimistic.** It is chosen as the best of 1,125 settings on the same queries on which it is reported; Section 8 is the unbiased estimate.

### 2.7 Supplementary analyses (not used for the choice)
- **Precision without unlabelled sightings:** set precision computed over the suggestion's labelled sightings only, because an unlabelled sighting may be a fragment of the right vehicle too short to take a GT label.
- **Effect of a threshold (Section 6):** the primary metric of the selected setting and of the baselines, and the number of the queries without a correct sighting that still receive a suggestion, under evaluation thresholds of 0.3 to 0.8.
- **Observation on the last suggestion metric:** under the pre-registered threshold semantics, whether a query receives a suggestion does not depend on the linking at all (it happens exactly when the search finds a hit), and without a threshold every query receives one. On S02 the metric covers 3 queries. It is reported for completeness; it cannot separate the settings.

---

## 3. Selection

*Pending.*

## 4. Linking quality

*Pending.*

## 5. Suggestions against the baselines

*Pending.*

## 6. Effect of a threshold

*Pending.*

## 7. Examples

*Pending.*

---

## 8. S05 (pending)

**Status: not run.** S05 has not been used in any form. The selected setting will be applied once, to the final S05 index, without any further selection; this section will then report the linking quality and the suggestion quality of the selected setting and of the baselines on S05, with τ of baseline (i) fixed at its S02 value.

```bash
uv run python apply_final.py --index <final S05 index> --checkpoint <fine-tuned checkpoint>.pt
```

The command writes the selected linking into the index, builds the S05 queries with the protocol of Section 2.5 (one per GT tracklet, the crop of its largest GT box, embedded with the embedder of the index), evaluates them as in Sections 4 and 5, and stores the result in `results/s05.json`. The index must have been built with `--gt-labels`.

**Possible later addition:** unlike those of S02, the cameras of S05 also appear in training scenarios (c010 in S03, c016 to c036 in S04; `vehicle_search/README.md`, Section 4.1), so a time gate on camera-pair transit times learned from the GT of S01, S03 and S04 is possible there. The gate interface of `vehicle_search.link` accepts such a gate as one more class; it is not implemented or evaluated here.

---

## 9. Conclusions

*Pending.*

## 10. Limitations

*Pending.*

---

## 11. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment; depends on `vehicle_search` (editable) |
| `common.py` | The grid of settings, the selection rule, paths |
