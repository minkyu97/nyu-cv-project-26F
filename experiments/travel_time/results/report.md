# Section 9.3.6 — Travel-time priors (SigLIP2-B, S05 GT)

**Date:** 2026-11-19 · **Branch:** `yoonji/travel-time` · **Data:** [`S05_results.json`](S05_results.json) (settings, checks, diagnostics and results for both scopes) · [`time_prior_comparison.csv`](time_prior_comparison.csv)

## What was run

| Item | Value |
| --- | --- |
| Task | Track → track vehicle retrieval. Every labelled tracklet with a correct match in another camera is a query; the gallery is every tracklet of the other cameras. |
| Model | **SigLIP2-B/16** (`google/siglip2-base-patch16-256`), public pretrained weights, no fine-tuning. Apple M2 MPS, float32. A tracklet is the box-area-weighted mean of up to 10 crop embeddings. |
| Prior training | **S04 GT only**: 71 vehicles, 319 tracklets. Same cameras as S05, different time period and vehicles. |
| Fixed settings | Range margin 10 s + 25% of the range; penalty −10; KDE bandwidth max(3 s, 0.2·std); **λ = 0.01**, chosen on an S04 half split (seed 0) before any S05 result. The full run re-derived the S04 prior, λ tuning and time checks and stopped if any differed from the stored values; none did. No S05 result was used to change a setting. |
| **small** scope | `S05_gt_f1000`: six §9.3.2 cameras, frames 1–1000. 153 tracklets, 96 queries, 11,899 candidate pairs. First run, kept unchanged. |
| **full** scope | `S05_gt`: all 19 cameras, all frames. 1,779 tracklets, 1,779 queries, 2,960,742 candidate pairs. Crops were streamed into the model, so no crop images were stored. |

Not run: CLIP ViT-B/16, the predicted-track (BoT-SORT) evaluation, and the fine-tuned team model, which is not available.

## Results

| Scope | Condition | Rank-1 | Recall@5 | mAP |
| --- | --- | ---: | ---: | ---: |
| small (96 queries, 46 vehicles) | None | **0.521** | **0.792** | **0.631** |
| small | Range | 0.354 | 0.510 | 0.446 |
| small | KDE | 0.417 | 0.635 | 0.503 |
| **full** (1,779 queries, 337 vehicles) | None | 0.617 | 0.781 | 0.407 |
| **full** | Range | **0.696** | **0.856** | **0.476** |
| **full** | KDE | 0.592 | 0.792 | 0.428 |

### Differences from None, with two kinds of 95% interval

| Scope | Condition | ΔmAP | query-level CI | **vehicle-level CI** | ΔRank-1 | query-level CI | **vehicle-level CI** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | Range | −0.185 | [−0.296, −0.078] | **[−0.335, −0.046]** | −0.167 | [−0.292, −0.042] | **[−0.337, 0.000]** |
| small | KDE | −0.129 | [−0.198, −0.063] | **[−0.217, −0.044]** | −0.104 | [−0.198, −0.010] | **[−0.223, +0.010]** |
| full | Range | +0.069 | [+0.054, +0.084] | **[+0.037, +0.103]** | +0.079 | [+0.058, +0.101] | **[+0.050, +0.110]** |
| full | KDE | +0.021 | [+0.011, +0.031] | **[+0.002, +0.041]** | −0.025 | [−0.045, −0.005] | **[−0.054, +0.003]** |

**How the intervals were computed.** Both are 2,000 paired bootstrap resamples with seed 0 and 95% percentile intervals. The point estimate (Δ) is the mean over queries in both cases.

- **Query-level CI** (first result; kept unchanged; `ci_unit = query`). The resampling unit is the query: one labelled tracklet with a correct match in another camera. A vehicle seen by k cameras gives k queries, so queries are not independent and this interval is too narrow.
- **Vehicle-level CI** (added; fields `d*_vehicle_lo/hi`). The resampling unit is the GT vehicle ID. Each resample draws vehicle IDs with replacement and includes all of each drawn vehicle's queries. The same vehicle draws are used for Range and KDE against None, so all three conditions are compared on identical samples.
  - It was computed from the cached embeddings with the stored λ. Before any new field was written, the recomputed metrics and query-level CIs had to equal the stored values exactly, and they did.
  - The implementation equals a brute-force per-vehicle resampling on synthetic data.

**Reading.** The vehicle-level intervals are 1.5–2.3× wider than the query-level ones.

| Scope | Condition | ΔmAP vs None | ΔRank-1 vs None |
| --- | --- | --- | --- |
| full | Range | Better; interval excludes zero | Better; interval excludes zero |
| full | KDE | Higher, but the lower bound is only +0.002 | No longer clearly negative; interval spans zero |
| small | Range | Worse; interval excludes zero | Interval reaches 0.000 at its upper bound |
| small | KDE | Worse; interval excludes zero | Interval spans zero |

- The two scopes still disagree, so the 100-s subset is not representative of the effect on full S05.
- With only 46 vehicles, the small-scope intervals are wide.

## How the conditions change scores

**Range ranks candidates down; it does not remove them.** An out-of-range candidate gets −10 added to its cosine score. On these sets cosine lies in [0.53, 0.99], so every penalised candidate falls below every in-range candidate. It stays in the list, keeps its cosine order among the other penalised candidates, and still counts toward AP. Recall@5 and Rank-1 change only through this reordering.

| Share of evaluated candidate pairs | small | full |
| --- | ---: | ---: |
| Candidates using a learned S04 pair range | 85.5% | 96.6% |
| Correct matches using a learned S04 pair range | 87.0% | 98.9% |
| Candidates using a fallback (all involve c010, which is not in S04) | 14.5% | 3.4% |
| Fallback because a shared-camera pair is missing from S04 | 0% | 0% |
| **Range: score changed, all candidates** | 75.9% | 91.0% |
| **Range: score changed, correct matches** | **46.3%** | **38.6%** |
| **Range: score changed, wrong candidates** | 76.2% | 91.2% |
| Range: penalised by the fallback window | 0% | 1.2% |
| Range: queries whose top-1 changed | 64.6% | 56.3% |
| KDE: score changed (correct / all) | 100% / 83.7% | 100% / 96.7% |
| KDE: mean adjustment, correct / wrong | −0.037 / −0.024 | −0.028 / −0.049 |
| KDE: queries whose top-1 changed | 33.3% | 57.6% |
| Candidates with a learned KDE density (pair has ≥ 2 S04 examples) | 31.2% | 40.5% |

**Camera mapping.** No remapping rule is used. S04 and S05 share camera IDs c016–c029 and c033–c036. The ordered pair (cA, cB) learned in S04 is applied to (cA, cB) in S05 by ID. S05/c010 is not in S04, so its pairs use the source fallbacks: the global 148.8 s gap window for Range, and an exponential in the gap for KDE. On full S05, 306 of the 342 ordered camera pairs evaluated have an S04 range; the other 36 all involve c010.

## Explaining the results: verified facts vs. inferences

### Verified (measured; stored in `S05_results.json`)

1. **The time base is correct.**
   - All 44 S04/S05 videos are 10 FPS, and their frame counts equal `cam_framenum`.
   - The S04 statistics match the original report: 71 vehicles, 572 pairs, 148.8 s window. So do the S05 gap statistics: median 23.9 s, 99th percentile 194.5 s.
   - The vectorised priors equal the scalar source functions in a 300 × 300 pair self-test.
2. **The range is reliable only when it rests on several S04 examples.** On full S05, the share of correct pairs inside the range is:

   | S04 examples for the pair | Correct pairs | Inside range |
   | --- | ---: | ---: |
   | 1 | 2,384 | 2.3% |
   | 2–4 | 3,736 | 62.0% |
   | 5 or more | 5,532 | 85.5% |

   324 of the 572 S04 pairs have exactly one example, so their range is a single value ±10 s.
3. **Correct pairs travelling against the S04 direction are mostly penalised.** Inside-range share by direction, relative to the sign of the S04 range centre:

   | Direction | Correct pairs | Inside range |
   | --- | ---: | ---: |
   | Same as S04 | 7,302 | 72.6% |
   | Opposite to S04 | 4,350 | 41.4% |

4. **S04 cameras record short, staggered windows.** On the c016→c033 route: c016 0–31 s, c020 26–73 s, c025 50–106 s, c029 126–152 s, c033 151–186 s. Each S04 pair can therefore only contain travel times within a bounded interval (`observable_in_S04_s` in the per-pair table). The S05 cameras record about 340–430 s at the same time.
5. **Range separates correct from wrong candidates far better on full S05.**
   - Full: it penalises 91.2% of wrong candidates and 38.6% of correct ones.
   - Small: 76.2% of wrong and 46.3% of correct.
6. **KDE behaves differently in the two scopes.**
   - Full: it lowers wrong candidates more than correct ones on average (−0.049 vs −0.028), consistent with the mAP gain. It still changes the top-1 of 57.6% of queries. Its Rank-1 change (−0.025) is negative on the query level, but the vehicle-level interval [−0.054, +0.003] includes zero.
   - Small: it lowers correct candidates more (−0.037 vs −0.024).
7. **The settings were not tuned on S05.** λ = 0.01 was chosen on S04 (held-out-half mAP 0.760 → 0.795) before any S05 result, and the full run confirmed the stored prior and λ were unchanged.

### Inferred (consistent with the facts above, not directly tested)

- **Why the scopes disagree.** In the small scope, every tracklet lies within the same 100 s, so wrong candidates are rarely far apart in time and the prior has little to remove. Its errors on correct pairs (fact 2, fact 3) then dominate. In full S05, many wrong candidates are minutes apart and get penalised (fact 5), which outweighs the correct pairs pushed down. The share of wrong candidates more than one window apart in each scope was not measured.
- **Why S04 is one-directional.** The staggered S04 recordings (fact 4) can only capture trips that start while the first camera records and end while the second does. This would explain both the one-direction ranges (fact 3) and the single-example pairs (fact 2). Whether traffic in S04 really is two-way during those windows was not checked.
- **Why KDE's Rank-1 does not improve while its mAP does.** KDE adjusts every score by a small amount (λ = 0.01). It improves the average position of correct matches but reshuffles near-tied top candidates. This was not analysed per query, and the Rank-1 drop itself is not clear at the vehicle level.
- **Comparison with the original report.** The original §9.3.6 found that range removal raises Rank-1 and, for weaker models, mAP. The full-S05 result here agrees in direction. The models, aggregation and gallery differ, so the numbers are not comparable.

## Limitations

- **One public model, not fine-tuned.** The original report finds that the benefit of the time prior shrinks as the Re-ID model gets stronger, which was not tested here.
- **Few vehicles in the small scope.** Even the vehicle-level intervals treat the 46 small-scope (337 full-scope) vehicles as independent draws; vehicles that interact at the same time and place are not modelled.
- **Unverified frame drops.** The AIC README warns that some frames are skipped or stuck. FPS and frame counts were checked, but per-frame drift was not.
- **Unverified camera identity.** S04↔S05 identity is supported by ID, resolution, ROI overlap and a coarse frame-correlation check, not by calibration.
- **Small embedding drift.** The full set was embedded with streamed crops instead of saved files. On the small set, this path reproduced the file-based tracklets exactly and the embeddings to a maximum absolute difference of 4.8e-7 (cosine ≥ 0.9999998).

## Next steps

Not run; each needs the owner's approval.

1. CLIP ViT-B/16 on the cached sets (`--models clip_b16`). The full S05 set would need its CLIP embeddings built first.
2. Predicted-track evaluation on `S05_botsort_f1000`, which is already embedded. A matching full-S05 predicted set would need detection on all 19 cameras, about 2 h on the M2.
3. A symmetric prior, or a range that requires a minimum number of S04 examples. This changes the method and needs team agreement.
