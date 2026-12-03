# Crop selection and aggregation for tracklet embeddings

A sighting (tracklet) of a vehicle in one camera spans tens to hundreds of frames, while the search index stores one embedding per sighting. Photo search compares the embedding of a user's photo with these sighting embeddings, and cross-camera linking compares sighting embeddings with each other. This experiment decides how a sighting embedding is built from the frames of a tracklet:

| Question | Section |
|---|---|
| How should the embeddings of several crops be combined (aggregation)? | 3 |
| How many crops are needed, and which frames should they come from (selection)? | 4 |
| Does removing the background from the crops help? | 5 |
| What does each choice cost? | 6 |
| Do the results obtained on ground-truth (GT) tracklets hold for tracklets from a detector and tracker (YOLO26x + ByteTrack)? | 7 |

---

## 1. Summary

All differences are absolute mAP differences between two settings evaluated on the same queries (mAP on a 0–1 scale, so 0.02 is two percentage points), with 95 % intervals from a bootstrap over vehicles. A range such as "0.02 to 0.06" gives the smallest and the largest difference over the models, scenarios and protocols of that comparison. The baseline is 5 evenly spaced crops with an area-weighted mean. Settings were selected on S02 and reported on S05 (Section 2.6).

| Question | Result |
|---|---|
| Aggregation (Section 3) | The **area-weighted mean** is the best aggregation that stores one vector per sighting. It beats the plain mean in both scenarios, both protocols and all three models: by 0.02 to 0.06 in photo search and 0.03 to 0.10 in linking. Quality weighting is not significantly better. Dropping the crops least similar to the mean (trimmed mean) is worse everywhere. Max similarity helps photo search but loses up to 0.07 in linking and stores K vectors. |
| Number of crops and selection (Section 4) | One crop loses 0.07 to 0.21. With area weighting, accuracy keeps rising slowly up to about 20 crops. With area weighting, choosing the largest boxes is much better than even spacing on S02 and slightly better or equal on S05. Excluding crops that touch the image border does not help. |
| Selection rule fixed in advance (Section 4.1) | Chose the 3 largest crops, area-weighted. On S05 this is no better than the baseline in photo search (CLIP-ReID −0.007, significant), so the choice made on S02 does not transfer. |
| Background removal (Sections 5, 7) | Lowers both Re-ID models by 0.008 to 0.060, on GT and on detected tracklets; no consistent effect on the generic SigLIP2-B. |
| Cost (Section 6) | Embedding takes 14 ms per sighting for 5 crops and 28 ms for 10 (SigLIP2-B in fp16, RTX 5090 Laptop; about twice as long in fp32). Storage does not depend on the number of crops, except for max similarity. |
| Detected tracklets (Section 7) | The differences found on GT tracklets hold on YOLO26x + ByteTrack tracklets and are larger. The 10 largest crops, area-weighted, beat the baseline by 0.014 to 0.034 in photo search and 0.024 to 0.058 in linking for all three models. |

**Conclusions**
- **Keep the area-weighted mean.** Do not add background removal, trimming or max similarity.
- **Use the 10 largest boxes instead of 5 evenly spaced ones** (chosen among up to 30 evenly spaced candidate frames, as here).
  - On detected S05 tracklets, photo-search mAP rises by 0.031 (SigLIP2-B) and 0.014 (CLIP-ReID), and linking mAP by 0.058 and 0.024.
  - The gain is consistent: it appears on S02 and S05, on GT and detected tracklets, for all three models and both protocols, with no loss and only one non-significant case (CLIP-ReID, photo search, S05 GT tracklets: +0.003). These cases are not independent evidence, since the S05 comparisons share vehicles and, for photo search, query crops.
  - The cost is twice the embedding time (about 37 s more for the 2,652 detected sightings of S05, SigLIP2-B in fp16) with the same index size.
  - Ten evenly spaced crops, area-weighted, is a more conservative alternative: smaller gains (0.007 to 0.029 on S05, GT and detected), and never significantly worse than the baseline.
- **Caveat:** this setting was identified after looking at S05, the scenario reserved for reporting (Section 4.2). Before it is treated as final, it should be confirmed on scenarios not used here (S01, S03 and S04 have GT and were not used, since no model is trained in this experiment).

---

## 2. Setup

### 2.1 Hardware and software
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 32 GB, Windows 11 + WSL2 (Linux 6.18) |
| Environment | uv project in this directory (`pyproject.toml`, `uv.lock`): Python 3.12, NumPy 2.5, torch 2.10.0 + CUDA 12.8, torchvision 0.25.0, transformers 5.22.1, onnxruntime-gpu 1.31.1, ultralytics 8.4.199 |
| Background removal | YOLO26x-seg (COCO), run on each crop |
| Detector and tracker (Section 7) | YOLO26x (COCO, input 640, fp16, car / bus / truck, score ≥ 0.1) + ByteTrack (ultralytics defaults) |

### 2.2 Embedding models
Three models are compared without any training, so that the conclusions do not depend on one model. The choice of the Re-ID model itself is outside the scope of this experiment.

| Name | Model | Output |
|---|---|---|
| SigLIP2-B (generic) | `google/siglip2-base-patch16-256`, image tower, input 256 × 256 | 768-d |
| CLIP-ReID (VeRi-776) | `occurra/vehicle_vit_clip_reid`, CLIP ViT-B/16 trained for vehicle Re-ID on VeRi-776, run in PyTorch; CLS token and projection concatenated, input 256 × 256, mean and standard deviation 0.5 | 1280-d |
| SigLIP2-ReID (reference) | `occurra/vehicle_reid_siglip2_naflex_512d` (ONNX), SigLIP2 NaFlex trained for vehicle Re-ID | 512-d |

- SigLIP2-ReID is the most accurate of the three, but its training data are not disclosed and may include CityFlowV2. It is therefore reported as a reference only; the selection rule and the recommendation are based on the other two models.
- Embeddings are L2-normalised.
- **Precision:** the two PyTorch models run in fp16. SigLIP2-ReID is run from its published ONNX export, an fp32 graph, and therefore runs in fp32; its PyTorch weights are published as well but were not used here. Because the models therefore run at different precisions, the effect was measured by embedding all original GT crops again with the PyTorch models in fp32 (`results/precision_check_crops_gt.json`):
  - The fp16 and fp32 embeddings of the same crop have a cosine similarity of at least 0.9995 (median 0.999997 or higher).
  - Over all 120 settings and both protocols, mAP changes by at most 0.0026 on S02 and 0.0005 on S05, and the differences to the baseline by at most 0.0027 and 0.0005. This is below the half-width of every interval reported in Section 4 (0.006 or more on S02, 0.004 or more on S05), so the precision does not affect the conclusions on accuracy.
  - The precision does affect the embedding throughput (Section 6).

### 2.3 Data
- **Dataset:** CityFlowV2 (AI City Challenge 2022, Track 1), 10 fps.
  - **S02** (4 cameras, 450 GT tracklets) is used to select settings.
  - **S05** (19 cameras, 1,779 GT tracklets) is used only to report results.
  - The GT annotates only vehicles that appear in two or more cameras, so every tracklet has at least one match in another camera.
- **GT tracklets (Sections 3 to 6):** the GT boxes of one vehicle in one camera. Using GT tracklets removes detection and tracking errors, so that only the processing of the crops is compared. Section 7 repeats the main comparison on detected tracklets.
- **Candidate crops:** up to 30 frames per tracklet, evenly spaced over the tracklet (all frames if the tracklet is shorter). Every selection method chooses from these candidates.
  - Each crop has a 5 % margin around the box and a longest side of at most 320 px.
  - Recorded per crop: box area, whether the box touches the image border (within 2 px, "truncated"), and sharpness (variance of the Laplacian).

| Scenario | Vehicles | Tracklets | Candidate crops | Crops per tracklet (median) | Tracklets with fewer than 30 frames | Truncated crops |
|---|---:|---:|---:|---:|---:|---:|
| S02 | 145 | 450 | 9,907 | 29 | 234 | 3.5 % |
| S05 | 337 | 1,779 | 49,269 | 30 | 228 | 6.4 % |

- **GT boxes are loose:** they are drawn with a margin, about twice the area of a tight box. Crops from GT boxes therefore contain more background than crops from detector boxes. This is one reason for the check in Section 7.

### 2.4 Evaluation protocols
Both protocols exclude the query's own camera from the gallery. The metric is mean average precision (mAP), which rewards ranking every correct sighting of the vehicle high, not only the first one. Rank-1 and Rank-5 accuracy (the share of queries with a correct sighting among the first one or five results) are stored in the result files but are not used for any decision.

| Protocol | Query | Gallery | Use in the system |
|---|---|---|---|
| **Photo search** | One crop per tracklet: the crop of its largest box over all frames, as a stand-in for a user's photo | Tracklet embeddings of the other cameras | Search with a photo |
| **Linking** | The tracklet embedding, built with the setting under test | Tracklet embeddings of the other cameras, built the same way | Linking sightings of a vehicle across cameras |

### 2.5 Selection and aggregation
**Selection** chooses K of the candidate crops, K ∈ {1, 3, 5, 10, 20, 30}. With K = 30 every method uses all candidates.

| Selection | Rule |
|---|---|
| uniform | Evenly spaced in time (K = 1: the middle crop) |
| uniform, untruncated | Evenly spaced among the crops that do not touch the image border (all crops if none is left) |
| largest | Largest boxes first. Large boxes are close in time, so the chosen crops are often similar to each other. |
| quality | Highest quality first, quality = box area × (0.3 if truncated) × √(sharpness ÷ highest sharpness in the tracklet) |

![Figure 1](results/figures/fig1_selection_examples.jpg)

*Figure 1. Crops chosen by each selection method (K = 5) for one S05 tracklet. Uniform selection includes distant, blurred crops at the start of the tracklet. Largest selection takes the five crops where the vehicle is closest, at the end of the tracklet, all touching the image border. Quality selection, which penalises truncation, takes three of its crops slightly earlier, before the vehicle reaches the border.*

**Aggregation** combines the embeddings of the K crops.

| Aggregation | Rule | Vectors stored per tracklet |
|---|---|---:|
| mean | Plain mean, then L2-normalised | 1 |
| area-weighted | Mean weighted by box area | 1 |
| quality-weighted | Mean weighted by the quality score above | 1 |
| trimmed | Mean after dropping the 30 % (rounded down) of crops least similar to the mean of the K crops; equal to the mean for K ≤ 3 | 1 |
| max | No aggregation: the score is the highest similarity over the K crops (photo search), or over the K × K crop pairs (linking) | K |

- **Change from the plan:** a weighting by the similarity to the tracklet mean (softmax, temperature 0.1) was planned instead of the trimmed mean. Within a tracklet, the similarity of the crops to their mean varies by only 0.02 (CLIP-ReID) to 0.11 (SigLIP2-ReID) on S02, so those weights were almost uniform; the trimmed mean tests the same idea without a temperature.

### 2.6 Confidence intervals and selection rule
- **Confidence intervals:** 95 % intervals come from 1,000 bootstrap resamples of the vehicles. A vehicle gives one query per camera it appears in (up to 18 on S05), and these queries are not independent, so a resample draws vehicles with replacement and keeps all queries of each drawn vehicle. The effective sample size is therefore the number of vehicles: 145 on S02 and 337 on S05. Two settings are compared on the same resamples (paired), which gives much narrower intervals for their difference than for the separate values. A difference is called significant when its interval excludes zero (marked * in the tables).
- **Change during the analysis:** the intervals were first computed with a bootstrap over queries and were replaced by the bootstrap over vehicles after the S05 results had been seen. Point estimates do not depend on this choice, and the setting chosen by the rule below is the same with both methods (only the per-model choice for CLIP-ReID changed, from largest, 3, area-weighted to largest, 1).
- **Selection rule (fixed before looking at S05):**
  1. For each model, take the settings whose S02 photo-search mAP is not significantly below the best setting.
  2. Among these, prefer one stored vector per tracklet (any aggregation but max), then the fewest crops, then the simplest selection and aggregation (order of the tables in Section 2.5).
  3. The rule's choice is the setting chosen in this way for both public-data models (SigLIP2-B and CLIP-ReID). Section 4.1 reports it; the setting recommended in the end (Section 4.2) differs from it.
- **Baseline:** uniform selection, K = 5, area-weighted aggregation, a simple setting that already combines several crops. All differences below are paired differences to the baseline unless stated otherwise.

---

## 3. Aggregation

![Figure 2](results/figures/fig2_aggregation.png)

*Figure 2. mAP difference of each aggregation to the plain mean of the same crops, S05. Filled circles: uniform selection, K = 5; hollow circles: uniform, K = 10; triangles: largest, K = 5.*

| Aggregation − plain mean (uniform, K = 5) | Photo search, S02 | Photo search, S05 | Linking, S02 | Linking, S05 |
|---|---|---|---|---|
| area-weighted | +0.021* / +0.021* / +0.029* | +0.033* / +0.019* / +0.056* | +0.101* / +0.045* / +0.056* | +0.062* / +0.029* / +0.071* |
| quality-weighted | +0.020* / +0.017* / +0.029* | +0.030* / +0.017* / +0.053* | +0.093* / +0.042* / +0.049* | +0.053* / +0.023* / +0.067* |
| trimmed | −0.024* / −0.010 / −0.022* | −0.026* / −0.009* / −0.006* | −0.044* / −0.021* / −0.048* | −0.037* / −0.007* / −0.022* |
| max | +0.036* / +0.027* / +0.031* | +0.034* / +0.017* / +0.059* | +0.019 / +0.045* / +0.013 | −0.070* / +0.002 / +0.005 |

Each cell lists SigLIP2-B / CLIP-ReID / SigLIP2-ReID. Each value is an mAP difference (aggregation − plain mean, both with uniform selection and K = 5) on the same queries; * marks a difference whose 95 % interval excludes zero.

- **Area weighting is the best single-vector aggregation.** With uniform selection it beats the plain mean in both scenarios, both protocols and all three models: by 0.02 to 0.06 mAP in photo search and by 0.03 to 0.10 in linking. Quality weighting is close to area weighting but not better, because the quality score is dominated by the box area: with uniform or largest selection and K = 3 to 20 (96 comparisons), its point estimate is higher in 3, by at most 0.002, and never significantly. Over all four selection methods (192 comparisons) it is higher in 12 and significantly so in one, by 0.0008 (quality selection, K = 3, SigLIP2-B, S05 photo search).
- **The trimmed mean is worse than the plain mean everywhere** (significantly in 11 of the 12 cells of the table). The crops it drops are not mainly small or large ones (37 % to 52 % of them have a box larger than the tracklet median), but 75 % to 81 % of them lie in the first or last fifth of the tracklet, against 40 % for crops chosen at random. These are the frames where the vehicle enters or leaves the view and is seen from another angle. Our interpretation is that these views are the ones other cameras are most likely to see, so dropping them removes useful information rather than noise.
- **Max similarity helps photo search but is unreliable for linking.** In photo search it is as good as or better than area weighting (S05: SigLIP2-B 0.395 vs 0.394, K = 5). In linking, the best of the K × K crop pairs is often a chance match between two different vehicles: with SigLIP2-B it loses 0.070 mAP on S05. It also stores K vectors per tracklet, which multiplies the index size and the search time by K.
- **With largest selection, the aggregation hardly matters** (triangles in Figure 2, all within −0.010 to +0.008 of the mean on S05): the chosen crops are similar in size and appearance, so every weighting gives nearly the same vector.

---

## 4. Number of crops and selection

![Figure 3](results/figures/fig3_crops_and_selection.png)

*Figure 3. mAP against the number of crops K for uniform and largest selection, with plain-mean (dashed) and area-weighted (solid) aggregation, S05. The star is the baseline. Quality selection behaves like largest selection on S05 (within 0.013 mAP everywhere) and untruncated selection like uniform selection (within 0.019 in both scenarios), so they are not drawn.*

**Differences to the baseline (uniform, K = 5, area-weighted), mAP:**

| Setting − baseline | Photo search, S02 | Photo search, S05 | Linking, S02 | Linking, S05 |
|---|---|---|---|---|
| uniform, 1 | −0.087* / −0.081* / −0.082* | −0.110* / −0.068* / −0.136* | −0.195* / −0.135* / −0.153* | −0.172* / −0.103* / −0.209* |
| uniform, 5, mean | −0.021* / −0.021* / −0.029* | −0.033* / −0.019* / −0.056* | −0.101* / −0.045* / −0.056* | −0.062* / −0.029* / −0.071* |
| uniform, 10, area | +0.005 / −0.002 / +0.001 | +0.010* / +0.007* / +0.009* | +0.007 / +0.017* / +0.006 | +0.020* / +0.013* / +0.018* |
| uniform, 20, area | +0.011* / +0.002 / +0.004 | +0.019* / +0.010* / +0.014* | +0.020* / +0.019* / +0.008* | +0.028* / +0.021* / +0.026* |
| largest, 1 | +0.012 / +0.019* / +0.017* | −0.034* / −0.025* / −0.016* | +0.121* / +0.070* / +0.039* | −0.018* / −0.029* / −0.032* |
| **largest, 3, area (selection rule)** | +0.036* / +0.024* / +0.016* | −0.005 / −0.007* / +0.005 | +0.147* / +0.084* / +0.041* | +0.022* / +0.004 / +0.005 |
| largest, 5, area | +0.030* / +0.018* / +0.017* | +0.003 / −0.003 / +0.011* | +0.135* / +0.075* / +0.037* | +0.029* / +0.009 / +0.015* |
| largest, 10, area | +0.028* / +0.015* / +0.015* | +0.011* / +0.003 / +0.017* | +0.104* / +0.056* / +0.029* | +0.034* / +0.015* / +0.027* |
| largest, 20, area | +0.021* / +0.007 / +0.010* | +0.018* / +0.009* / +0.017* | +0.049* / +0.029* / +0.018* | +0.036* / +0.021* / +0.032* |

Each cell lists SigLIP2-B / CLIP-ReID / SigLIP2-ReID. Each value is an mAP difference (row setting − baseline) on the same queries; * marks a difference whose 95 % interval excludes zero. The intervals are in `results/eval_crops_gt.json`; their half-width is 0.004 to 0.019 on S05 and 0.006 to 0.030 on S02.

**mAP of the baseline, for reference:**

| | SigLIP2-B | CLIP-ReID | SigLIP2-ReID |
|---|---:|---:|---:|
| Photo search, S02 / S05 | 0.665 / 0.394 | 0.700 / 0.315 | 0.909 / 0.662 |
| Linking, S02 / S05 | 0.557 / 0.379 | 0.647 / 0.320 | 0.885 / 0.678 |

- **One crop is not enough.** A single middle crop loses 0.07 to 0.21 mAP against the baseline. If only one crop is used, it should be the largest one (S05 photo search: SigLIP2-B 0.360 vs 0.284 for the middle crop).
- **With area weighting, more crops help a little, up to about 20.** On S05, K = 10 adds 0.007 to 0.010 mAP in photo search and 0.013 to 0.020 in linking, and K = 20 adds 0.010 to 0.019 and 0.021 to 0.028; all these gains are significant. On S02 the same direction is seen but only some of the gains are significant. With the plain mean, largest selection loses accuracy beyond K = 10 (dashed orange lines in Figure 3), because small crops enter the mean with full weight.
- **Excluding truncated crops does not help.** Only 3.5 % (S02) and 6.4 % (S05) of the crops touch the image border. Over 240 paired comparisons (3 models × 2 scenarios × 2 protocols × K = 3 to 20 × 5 aggregations), untruncated selection is significantly better than uniform selection in 1 (by 0.005) and significantly worse in 96 (by up to 0.019).
- **Largest selection is much better than uniform selection on S02, but not on S05.** On S02, the largest three crops beat the baseline by 0.016 to 0.036 in photo search and by 0.041 to 0.147 in linking. On S05, the same setting is no better than the baseline in photo search (−0.007 to +0.005) and better in linking only with SigLIP2-B. The difference between the scenarios is not explained by the spread of box sizes: S05 tracklets vary more in size than S02 tracklets (largest box 4.2 times the median box, against 2.0 on S02), which would favour largest selection on S05 rather than S02. S02 has only 4 cameras and 450 tracklets, so its preferences may be specific to its few camera views.

### 4.1 What the selection rule chose
The rule of Section 2.6 chose **largest, K = 3, area-weighted** for both public-data models (the per-model choices were largest, 3, mean for SigLIP2-B; largest, 1 for CLIP-ReID and for SigLIP2-ReID).

- On S05, this choice is not better than the baseline in photo search (SigLIP2-B −0.005, CLIP-ReID −0.007*, SigLIP2-ReID +0.005). In linking it is better with SigLIP2-B (+0.022*) and equal with the other two models.
- The rule therefore does not transfer from S02 to S05. Two properties of the rule contribute. S02 is small, so many settings are statistically tied with the best one, and the tie-break "fewest crops" then picks K = 3. On S05, where the intervals are narrower, more crops are measurably better.

### 4.2 A setting that is better in both scenarios (found after looking at S05)
Reading Section 4 across both scenarios, **largest selection with K = 10 or K = 20 and area weighting** is at least as good as the baseline in every model, protocol and scenario:

| vs baseline | Significant gains | Not significant | Significant losses |
|---|---:|---:|---:|
| largest, 10, area-weighted | 11 of 12 | 1 (CLIP-ReID, photo search, S05: +0.003) | 0 |
| largest, 20, area-weighted | 11 of 12 | 1 (CLIP-ReID, photo search, S02: +0.007) | 0 |
| uniform, 20, area-weighted (for comparison) | 10 of 12 | 2 (photo search, S02: CLIP-ReID +0.002, SigLIP2-ReID +0.004) | 0 |

The gains are modest on S05 (photo search +0.003 to +0.018, linking +0.015 to +0.036) and large for linking on S02. Because these settings were identified after looking at S05, they are a candidate rather than a validated result. Section 7 checks K = 10 on detected tracklets; K = 10 is preferred to K = 20 because it gives most of the gain at half the embedding cost.

---

## 5. Background removal

![Figure 4](results/figures/fig4_background.png)

*Figure 4. mAP difference between background-removed and original crops, S05, for the baseline (hollow) and the setting chosen by the rule of Section 2.6 (filled). Blue: GT tracklets; orange: detected tracklets (Section 7).*

The background is removed with YOLO26x-seg run on each crop: the vehicle mask that best covers the crop centre is dilated by 5 px and everything else is painted mid-grey. A mask was found for 99.9 % (S02) and 98.9 % (S05) of the crops; the mask covers a median 40 % of the crop. Queries and gallery crops are processed in the same way.

| Background removed − original | Photo search, S02 | Photo search, S05 | Linking, S02 | Linking, S05 |
|---|---|---|---|---|
| baseline (uniform, 5, area) | −0.018* / −0.037* / −0.045* | +0.001 / −0.017* / −0.058* | −0.025* / −0.017 / −0.057* | −0.001 / −0.008* / −0.060* |
| largest, 3, area (selection rule) | −0.019 / −0.044* / −0.057* | +0.011* / −0.016* / −0.053* | −0.025* / −0.043* / −0.060* | +0.008 / −0.018* / −0.052* |

Each cell lists SigLIP2-B / CLIP-ReID / SigLIP2-ReID. Each value is an mAP difference (background-removed crops − original crops, queries and gallery processed alike) on the same queries; * marks a difference whose 95 % interval excludes zero.

- **Background removal lowers the accuracy of both Re-ID models** in every comparison, by 0.008 to 0.060 mAP (significantly in 23 of 24, counting the detected tracklets of Section 7). Possible causes are parts of the vehicle cut off at the mask boundary and crops that no longer look like the training images of these models, which included the background.
- **For the generic SigLIP2-B the effect is small and inconsistent:** a loss on S02 and no change or a gain of about 0.01 on S05.
- Background removal also needs a segmentation pass over every crop (about 5 minutes for the 61,000 crops here). It is not recommended.

---

## 6. Cost

![Figure 5](results/figures/fig5_cost.png)

*Figure 5. S05 mAP against the embedding time per tracklet (largest selection, area-weighted aggregation, K = 1 to 30). Time = K ÷ embedding throughput at the precision used in the experiment, crops already decoded. The horizontal offset of SigLIP2-ReID (fp32) against the other two models (fp16) reflects the precision, not the model.*

| Model | Throughput as run (crops/s) | Throughput in fp32 (crops/s) | Time per tracklet as run, K = 5 | K = 10 | K = 20 |
|---|---:|---:|---:|---:|---:|
| SigLIP2-B | 362 (fp16) | 183 | 14 ms | 28 ms | 55 ms |
| CLIP-ReID | 354 (fp16) | 172 | 14 ms | 28 ms | 57 ms |
| SigLIP2-ReID | 189 (fp32) | 199 | 27 ms | 53 ms | 106 ms |

Throughput was measured over all 61,405 original crops of S02 and S05 (batch 64, preprocessing included, decoding excluded). "As run" is the precision used in the experiment (Section 2.2). The fp32 column comes from a second run with all three models in fp32 (`results/embed_crops_gt_fp32.json`). SigLIP2-ReID ran in the same way in both runs and measured 189 and 199 crops/s, so the two runs are comparable within about 5 %.

- **The throughput difference between the models comes from the precision, not from the models.** In fp32 the three models embed 172 to 199 crops/s. Running the PyTorch models in fp16 doubles their throughput without a measurable effect on accuracy (Section 2.2). The table does not show that SigLIP2-ReID is a slower model; it was not run in fp16 here, neither from an fp16 ONNX graph nor from its PyTorch weights.

- **Embedding cost grows linearly with K, but stays small for an offline index.** For the 2,652 detected tracklets of S05 (Section 7), K = 10 instead of K = 5 adds about 37 s of embedding with SigLIP2-B in fp16 (67 to 77 s for the three models in fp32); K = 20 adds about 1.8 min in fp16. Every setting reads the same candidate frames from the video, so decoding does not depend on K.
- **Storage and search time do not depend on K** for every aggregation except max, which stores K vectors per sighting.
- **Largest selection needs the whole tracklet before choosing,** since it ranks the boxes of all candidate frames. This is not a constraint for the offline index, which is built after tracking.

---

## 7. Check on detected tracklets

An index built from video uses tracklets from a detector and tracker, not GT tracklets. Detected boxes fit the vehicle tightly, tracklets can be fragmented, and the gallery contains vehicles that the GT does not annotate. This section repeats the comparison of a few settings on detected tracklets of S05.

### 7.1 Detected tracklets
- **Tracking:** every frame of the 19 S05 cameras, with YOLO26x + ByteTrack (Section 2.1). With the ultralytics defaults, ByteTrack keeps a track that has lost its detections for 30 frames, which is 3 s at the 10 fps of these videos; a shorter buffer was not tested. Tracklets shorter than 10 frames, mostly outside the region of interest, or static (parked vehicles) are dropped.
- **GT labels (evaluation only):** each detected tracklet takes the GT vehicle whose box it overlaps with IoU ≥ 0.3 on at least half of its frames within that vehicle's annotated span, or no label. Unlabelled tracklets, mostly vehicles seen by one camera only, stay in the gallery as distractors.
- **Queries:** photo search uses the same GT query crops as Sections 3 to 6 (1,776 of them, from 337 vehicles, have a labelled detected tracklet in another camera). Linking uses the 1,771 labelled detected tracklets, from 334 vehicles, that have a match in another camera.
- **Crops:** candidate crops, selection and aggregation are exactly as for GT tracklets (Section 2), with the detector boxes.

| Item | Value |
|---|---:|
| Tracks from ByteTrack | 8,755 |
| Tracklets after the filter | 2,652 |
| Tracklets with a GT label | 1,775 (66.9 %) |
| GT tracklets covered by at least one detected tracklet | 1,632 of 1,779 (91.7 %) |
| Detected tracklets per covered GT tracklet | 1.09 |
| Frames per tracklet (median; GT tracklets: 73) | 117 |
| Candidate crops / truncated crops | 74,487 / 6.8 % |
| Crops with a vehicle mask (background removal) / mask area | 87.8 % / 66 % of the crop (GT boxes: 98.9 % / 42 %) |

Most of the uncovered GT tracklets are in cameras c019 and c024, where vehicles pass close to the camera within about half a second. Their GT tracklets have a median of 5 and 6 frames, so the 10-frame minimum drops them (56 of 60 GT tracklets in c019, 53 of 69 in c024).

### 7.2 Results

![Figure 6](results/figures/fig6_detected_tracklets.png)

*Figure 6. mAP difference of four settings to the baseline on GT tracklets (hollow, blue) and on detected tracklets (filled, orange), S05. The last two settings in each group were added after Sections 3 to 6.*

| Setting | Photo search, detected | Photo search, GT | Linking, detected | Linking, GT |
|---|---|---|---|---|
| baseline (uniform, 5, area), mAP | 0.342 / 0.272 / 0.580 | 0.394 / 0.315 / 0.662 | 0.280 / 0.260 / 0.541 | 0.379 / 0.320 / 0.678 |
| uniform, 1 | −0.159* / −0.094* / −0.225* | −0.110* / −0.068* / −0.136* | −0.175* / −0.117* / −0.308* | −0.172* / −0.103* / −0.209* |
| uniform, 10, area | +0.011* / +0.010* / +0.014* | +0.010* / +0.007* / +0.009* | +0.016* / +0.015* / +0.029* | +0.020* / +0.013* / +0.018* |
| largest, 3, area (selection rule) | +0.005 / −0.009* / +0.018* | −0.005 / −0.007* / +0.005 | +0.025* / −0.007 / +0.027* | +0.022* / +0.004 / +0.005 |
| **largest, 10, area** | +0.031* / +0.014* / +0.034* | +0.011* / +0.003 / +0.017* | +0.058* / +0.024* / +0.057* | +0.034* / +0.015* / +0.027* |

Each cell lists SigLIP2-B / CLIP-ReID / SigLIP2-ReID. The first row gives mAP; the other rows give mAP differences (row setting − baseline) on the same queries; * marks a difference whose 95 % interval excludes zero.

| Background removed − original, detected tracklets | Photo search | Linking |
|---|---|---|
| baseline (uniform, 5, area) | −0.002 / −0.019* / −0.038* | −0.009* / −0.016* / −0.042* |
| largest, 10, area | −0.004 / −0.017* / −0.046* | −0.009* / −0.019* / −0.049* |

Each cell lists SigLIP2-B / CLIP-ReID / SigLIP2-ReID. Each value is an mAP difference (background-removed crops − original crops) on the same queries; * marks a difference whose 95 % interval excludes zero.

- **Accuracy is lower on detected tracklets**, by 0.04 to 0.08 mAP in photo search and 0.06 to 0.14 in linking, because of missed vehicles, fragmented tracklets and unannotated vehicles in the gallery.
- **The differences between settings keep their sign and grow.** One crop loses even more (up to −0.31). Ten evenly spaced crops gain 0.010 to 0.029. The ten largest crops gain 0.014 to 0.034 in photo search and 0.024 to 0.058 in linking, about twice their gain on GT tracklets; the gain is significant for all three models and both protocols. The cause of the larger gain was not identified: detected tracklets are longer than GT tracklets (median 117 against 73 frames) but do not vary more in box size (largest box 3.5 times the median box, against 4.2).
- **The setting chosen by the rule stays mixed:** better for SigLIP2-B in linking and for SigLIP2-ReID, but worse for CLIP-ReID in photo search (−0.009).
- **Background removal still lowers the accuracy of both Re-ID models** (−0.016 to −0.049), although the detector boxes contain less background than the GT boxes. For SigLIP2-B the effect is between −0.009 and 0.

---

## 8. Conclusions

1. **How the crops are combined matters more than how many are used, once there are a few.** Area weighting is a consistent gain over the plain mean, and largest selection with area weighting is the best single-vector representation found here. Ideas that discard crops (trimmed mean, excluding truncated crops) or the background lower the accuracy.
2. **A single crop is not enough for a sighting.** Even the largest crop alone loses against five area-weighted crops on S05. Several crops are needed because different frames show different sides of the vehicle, and other cameras may see any of them.
3. **The fixed selection rule picked too few crops.** S02 is too small to separate settings that differ by 0.01 mAP, and the tie-break "fewest crops" favoured K = 3. On S05, on GT and detected tracklets, 10 to 20 crops are measurably better. A future selection should use a larger validation set (for example S01, S03 and S04 together) or a tie-break that does not favour the cheapest setting when the cost difference is negligible, as it is here.
4. **The recommended change is modest but consistent:** the 10 largest of up to 30 evenly spaced candidates, area-weighted. It costs about 14 ms more per sighting at indexing time with a model run in fp16 (25 to 29 ms in fp32) and nothing at search time.
5. **These choices do not depend on the Re-ID model.** All conclusions hold for a generic model, a vehicle Re-ID model trained on another dataset and a reference model with roughly twice their accuracy on S05. They can be applied to whichever model the team selects.

---

## 9. Limitations

- **Selection was done on a small scenario.** S02 has 4 cameras and 450 tracklets. Its intervals are wide, and its preference for very few large crops did not carry over to S05. The candidate of Section 4.2 was found by looking at S05, the scenario used for reporting.
- **The photo query is simulated.** The query is the largest GT crop of a tracklet from the same videos. Real user photos differ in resolution, angle and lighting. Because this query is itself a large crop, it may favour gallery crops of similar size, i.e. largest selection; the linking protocol, which has no such query, shows the same tendency on S02 and a smaller one on S05.
- **Candidate crops are limited to 30 per tracklet.** Long tracklets have more frames; the largest box of the full tracklet may fall between candidates. The query crop, in contrast, is taken from all frames.
- **No fine-tuned model was tested.** A Re-ID model fine-tuned on CityFlowV2 may depend less on the choice of crops. The three models differ widely in accuracy (S05 photo-search mAP 0.31 to 0.66), and the main conclusions hold for all three.
- **Time and position are not used.** All results use appearance only. Travel-time priors between cameras, which a complete system would add, change the ranking of linking candidates.
- **Short sightings are missing from the detected gallery.** The 10-frame minimum of the tracklet filter drops most vehicles in cameras where they pass within about half a second (c019, c024; Section 7.1). This affects which sightings exist in the index, not how they are embedded, and is left to the design of the tracklet filter.

---

## 10. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment |
| `common.py` | Dataset access, GT loading, IoU, GT labelling of detected tracklets |
| `embedders.py` | The three embedding models |
| `extract_crops.py` | Candidate crops of GT or detected tracklets, with box area, truncation and sharpness |
| `seg_crops.py` | Background-removed copies of the crops (YOLO26x-seg) |
| `embed.py` | Embeddings of all crops, embedding throughput; `--fp32` runs the PyTorch models in fp32 |
| `evaluate.py` | Selection × K × aggregation, background removal, both protocols, bootstrap intervals, selection rule; Section 7 with `--configs-from`; fp16 against fp32 embeddings with `--precision-check` |
| `yolo_tracklets.py` | YOLO26x + ByteTrack tracklets for Section 7 |
| `plot_results.py` | Figures |
| `results/eval_crops_gt.json` | All results on GT tracklets (every setting, both scenarios, both protocols, with intervals) |
| `results/eval_crops_yolo.json` | Results on detected tracklets |
| `results/precision_check_crops_gt.json` | Effect of the precision of the PyTorch models: every setting with fp16 and with fp32 embeddings |
| `results/crops_*_summary.json`, `results/seg_*_summary.json`, `results/embed_*.json`, `results/yolo_tracklets_S05.json` | Crop counts, background removal coverage, embedding throughput (`embed_crops_gt_fp32.json`: all models in fp32), tracking counts |
| `results/figures/` | Figures 1 to 6 |
