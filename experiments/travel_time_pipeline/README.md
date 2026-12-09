# Travel-time priors on main's final pipeline

This experiment re-runs the travel-time prior comparison of `experiments/travel_time` (PR #7, §9.3.6) on the inputs of main's final pipeline. PR #7's results stay unchanged in `experiments/travel_time/results/` and are the baseline here. The evaluation is PR #7's; only the inputs change.

**Status: plan written before any result (2026-12-03).** Sections 1–4 are fixed. Results will be added below them. The plan is not changed after results exist; any later change is listed in Section 6 with its date.

## 1. What changes and what stays

| | PR #7 (baseline) | This experiment |
| --- | --- | --- |
| Predicted tracklets | §9.3.2 BoT-SORT tracks, small scope only, never evaluated | main's pipeline (#11 choice): YOLO26x (score > 0.1, car/bus/truck, fp16, batch 8) → class-agnostic NMS IoU 0.40 → BoT-SORT → `vehicle_search` tracklet filter (≥ 10 frames, ≥ 50 % bottom-centre points in the ROI, not static). Detections are computed by `vehicle_search` itself. Small and full scope. |
| GT tracklets | all GT boxes of one vehicle in one camera | unchanged |
| Crops | up to 10 evenly spaced, 5 % margin, longest side 320 px | up to 30 evenly spaced candidates, 5 % margin, longest side 512 px, JPEG q92 (`vehicle_search.crops`); the **10 largest**, area-weighted mean |
| Embedder | public SigLIP2-B/16-256, fp32 | (bridge) the same public SigLIP2-B/16-256 through `vehicle_search.embedders` (fp16, batch 64); (final) the fine-tuned SigLIP2-B/16-384 of #11, SHA-256 `484a8006…`; (variant, added after the plan, Section 6) an earlier checkpoint of the same training recipe, SHA-256 `6966558f…` |
| Labels of predicted tracklets | per-frame Hungarian IoU ≥ 0.3, majority id, ≥ max(3, 50 %) of in-span frames | the same rule, from `vehicle_search/gt.py` |
| Priors, conditions, metrics, bootstrap | None / Range / KDE; S04 GT prior; Rank-1, Recall@5, mAP; 2,000 paired resamples (query- and vehicle-level), seed 0 | unchanged: the functions of `experiments/travel_time/evaluate.py` are imported and called, not copied or modified, in that directory's locked environment |

The S04 prior (range, KDE, global window) and the time check must equal those stored in PR #7's `results/S05_results.json`, or the evaluation stops. Neither depends on the embeddings.

Three runs give a chain from PR #7's inputs to the final inputs:

1. **PR #7**: public SigLIP2-B/256 on PR #7 crops (stored results).
2. **Bridge**: the same public model on the pipeline crops and pipeline tracklets. Compared with run 1, this isolates the crop and tracker change.
3. **Fine-tuned**: the fine-tuned SigLIP2-B/384 on the same inputs as run 2. Compared with run 2, this isolates the embedder. Each checkpoint is a separate row of run 3, identified by its whole-file SHA-256 (Section 5F.0): `finetuned` = #11's `484a8006…` (primary), `ft_6966558f` = an earlier training run of the same recipe (second row).

## 2. KDE weight λ (fixed before any result)

The Range prior has no λ. Everything in this section applies to KDE only.

- **(a) Primary: λ tuned on S04, as in PR #7.** The KDE is fitted on half of the S04 GT vehicles (seed 0), and λ is the value of the grid {0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2} with the highest mAP on the other half (`evaluate.tune_lambda`). This is done separately for each embedder, on its own S04 GT embeddings.
  - **Stated bias (fine-tuned run):** the fine-tuned embedder was trained on S01, S03 and S04 (`experiments/detector_tracker_search/results/checkpoint_records.json`). Its S04 cosine scores therefore come from vehicles seen in training and are likely more separable than on unseen footage. This would favour a smaller λ on S04 than would suit S05.
  - The public bridge model has no such bias.
- **(b) Sensitivity: λ = 0.01,** the value PR #7 tuned for the public SigLIP2-B/256. It is reported for every embedder and set as a second KDE row, `kde_lambda_pr7`, with the same intervals.
- **(c) Descriptive: the S05 λ sweep.** mAP, Rank-1 and Recall@5 of KDE on each S05 set for every λ of the grid. It is labelled descriptive and is **not used to select λ** or any other setting.
- If (a) selects λ = 0, the primary KDE row equals None. It is still reported as such.

## 3. Sets

| Set | Type | Scope | Content |
| --- | --- | --- | --- |
| `S04_gt` | GT | – | S04 GT tracklets, all 25 cameras; used only for λ tuning (a) |
| `S05_gt_f1000` | GT | small | cameras c010/c016/c020/c025/c029/c033, frames 1–1000 |
| `S05_gt` | GT | full | all 19 S05 cameras, all frames |
| `S05_pipe_f1000` | predicted | small | pipeline index of the 6 small-scope cameras, frames 1–1000 (detected and tracked on that range only, like PR #7's f1000 tracks) |
| `S05_pipe` | predicted | full | pipeline index of all 19 S05 cameras, all frames |

S04 predicted sightings are not built (owner decision): λ is tuned on S04 GT, as in PR #7.

Queries, gallery and positives follow PR #7: every labelled tracklet with a same-id tracklet in another camera is a query, the gallery is every tracklet of the other cameras (unlabelled predicted tracklets included, as distractors), and a positive is a gallery tracklet with the query's GT id.

## 4. Steps and code

| Step | Command | Environment |
| --- | --- | --- |
| 1 | `uv sync` here; `uv sync --locked` in `../travel_time` | – |
| 2–3 | `build_inputs.py index --set S05_pipe[_f1000] --embedder siglip2_b_256`: detection, tracking, filter, crops, bridge embedding, GT labels (`vehicle_search.build_index.build`) | this directory |
| 4 | `build_inputs.py gt-crops --set S04_gt / S05_gt / S05_gt_f1000` | this directory |
| 5 | `build_inputs.py gt-embed …` and `index …` with `--embedder finetuned` (**needs the checkpoint**) | this directory |
| 6 | `build_inputs.py export --set <set> --embedder <e>`: writes `cache/tt/<set>/` in `travel_time`'s cache format, listing only the 10 selected crops per tracklet, so that `evaluate.load_set`'s area-weighted mean is the sighting embedding. For predicted sets this is checked against the index's `embeddings.npy`. | this directory |
| 7 | `evaluate_pipeline.py`: S04 prior and time guard against PR #7; λ (a), (b), (c); None / Range / KDE with query- and vehicle-level intervals | `../travel_time` (`uv run --project ../travel_time --locked`) |
| 8 | `evaluate_pipeline.py --compare`: PR #7 vs bridge (and fine-tuned), descriptive | `../travel_time` |

The vehicle_search stage caches, indexes, GT crops and exported inputs are under `cache/` (Git-ignored). The weights of YOLO26x are read from `vehicle_search/weights/yolo26x.pt` (SHA-256 `9fdd44a3…`, Git-ignored).

---

## 5. Results: bridge run (public SigLIP2-B/256 on the pipeline inputs)

Run on 2026-12-03 (evaluation at 17:53 UTC; Sections 1–4 were last written at 17:18 UTC). Host cuda2.cims.nyu.edu, RTX 2080 Ti (GPU 1), fp16. The fine-tuned runs (Section 1, run 3) are in Section 5F.

**Checks that passed before any metric was written**
- The S04 prior block and the time check equal PR #7's stored values.
- On the GT sets, the number of tracklets (S04 319, S05 1,779, small 153), queries (1,779 / 96), candidate pairs (2,960,742 / 11,899) and the Range penalty shares (91.0 % of candidates, 38.6 % of correct matches on full S05) equal PR #7's. Range depends only on times, so this confirms that the same tracklets and times are evaluated.
- The exported sighting embeddings of the predicted sets equal the index's `embeddings.npy` to 3e-8.
- The exported times equal `travel_time`'s `global_time` (deviation < 1e-6 s).

### 5.1 λ

| | S04 held-out-half mAP by λ (0 / 0.005 / 0.01 / 0.02 / 0.05) | λ (a) |
| --- | --- | ---: |
| PR #7 (public, PR #7 crops) | 0.760 / 0.788 / **0.795** / 0.787 / 0.753 | 0.01 |
| Bridge (public, pipeline crops) | 0.759 / 0.773 / 0.783 / **0.791** / 0.767 | 0.02 |

### 5.2 Differences from None (bridge)

Vehicle-level 95 % intervals; * marks an interval that excludes zero.

| Set | Scope | n queries / vehicles | None mAP | Range ΔmAP | KDE (a) λ = 0.02 ΔmAP | KDE (b) λ = 0.01 ΔmAP | None R1 | Range ΔR1 | KDE (a) ΔR1 | KDE (b) ΔR1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S05_gt_f1000 | small, GT | 96 / 46 | 0.695 | −0.253* [−0.400, −0.113] | −0.297* [−0.424, −0.175] | −0.142* [−0.232, −0.061] | 0.604 | −0.250* [−0.410, −0.094] | −0.292* [−0.432, −0.161] | −0.135* [−0.253, −0.031] |
| S05_gt | full, GT | 1,779 / 337 | 0.420 | **+0.060*** [+0.026, +0.097] | −0.026 [−0.053, +0.001] | +0.032* [+0.014, +0.051] | 0.610 | **+0.072*** [+0.043, +0.105] | −0.057* [−0.087, −0.025] | −0.021 [−0.045, +0.005] |
| S05_pipe_f1000 | small, predicted | 88 / 40 | 0.678 | −0.291* [−0.441, −0.136] | −0.337* [−0.461, −0.209] | −0.208* [−0.308, −0.114] | 0.625 | −0.284* [−0.451, −0.114] | −0.375* [−0.517, −0.229] | −0.227* [−0.344, −0.118] |
| S05_pipe | full, predicted | 1,678 / 334 | 0.387 | **+0.049*** [+0.015, +0.086] | −0.056* [−0.083, −0.028] | +0.004 [−0.015, +0.025] | 0.532 | **+0.088*** [+0.058, +0.119] | −0.058* [−0.090, −0.026] | −0.030* [−0.057, −0.002] |

Predicted sets: S05_pipe has 2,452 sightings (1,681 GT-labelled; 1,625 of 1,779 GT tracklets covered), and S05_pipe_f1000 has 214 (148 labelled; 142 of 153 covered). The unlabelled sightings stay in the gallery as distractors.

### 5.3 S05 λ sweep (descriptive, policy (c); not used for selection)

| Set | mAP at λ = 0 / 0.005 / 0.01 / 0.02 / 0.05 / 0.1 / 0.2 |
| --- | --- |
| S05_gt_f1000 | 0.695 / 0.638 / 0.553 / 0.398 / 0.277 / 0.179 / 0.114 |
| S05_gt | 0.420 / **0.472** / 0.452 / 0.394 / 0.311 / 0.245 / 0.188 |
| S05_pipe_f1000 | 0.678 / 0.597 / 0.470 / 0.341 / 0.186 / 0.155 / 0.143 |
| S05_pipe | 0.387 / **0.420** / 0.391 / 0.331 / 0.253 / 0.204 / 0.160 |

### 5.4 PR #7 → bridge (descriptive; different inputs, so no paired interval)

| Set | Condition | PR #7 mAP / R1 | Bridge mAP / R1 |
| --- | --- | --- | --- |
| S05_gt_f1000 | None | 0.631 / 0.521 | 0.695 / 0.604 |
| S05_gt_f1000 | Range | 0.446 / 0.354 | 0.442 / 0.354 |
| S05_gt | None | 0.407 / 0.617 | 0.420 / 0.610 |
| S05_gt | Range | 0.476 / 0.696 | 0.481 / 0.682 |
| S05_gt | KDE λ = 0.01 | 0.428 / 0.592 | 0.452 / 0.589 |

All rows, including Recall@5 and the query-level intervals: `results/comparison_pr7.json`, `results/S05_results.json`.

### 5.5 Verified facts and inferences

**Verified (stored in `results/S05_results.json`)**
1. **Range on full S05 improves mAP and Rank-1 on both GT and predicted tracklets.** The vehicle-level intervals exclude zero. The GT gain (+0.060 mAP) is close to PR #7's (+0.069).
2. **Range lowers every metric in the small scope**, on GT and on predicted tracklets, as in PR #7.
3. **KDE with λ (a) = 0.02 does not help on full S05.**
   - GT: −0.026 mAP, interval reaching +0.001; −0.057 Rank-1*.
   - Predicted: −0.056 mAP*.
   - With PR #7's λ = 0.01 (b), KDE gives +0.032 mAP* on GT and +0.004 on predicted.
4. **λ (a) moved from 0.01 (PR #7) to 0.02 with the pipeline crops.** On S04 the mAP at 0.01 and 0.02 differ by 0.007 (0.783 vs 0.791).
5. **On S05 every KDE weight of the grid lowers the small-scope mAP.** On the full sets, mAP peaks at λ = 0.005 (descriptive).
6. **The pipeline crops raise None mAP on the GT sets** (full +0.013, small +0.064 against PR #7), with the same public model. Full-scope Rank-1 is about the same (0.610 vs 0.617).

**Inferred (not tested)**
- The S04 λ tuning is flat between 0.01 and 0.02 (fact 4), while on S05 the KDE result changes sign between them (fact 3). λ (a) therefore looks fragile: the KDE result depends on a choice that S04 hardly distinguishes. Range has no such setting and gives the same direction on GT and predicted tracklets.
- Predicted tracklets lower None mAP (0.387 vs 0.420 on full S05). This is consistent with fragmentation and distractors (2,452 sightings for 1,779 GT tracklets, 771 unlabelled), but it was not decomposed.

## 5F. Results: fine-tuned runs (run 3)

### 5F.0 Checkpoints

Each fine-tuned checkpoint is one row here and one model in the results, identified by its whole-file SHA-256 (`vehicle_search.cache.sha256_file`; recorded in every build record of `results/builds.json` and in the exported `cache/tt/<set>/<model>.json`).

| Run label (model) | Role | Checkpoint SHA-256 | Source | Epoch / S02 val mAP | S05 GT-tracklet mAP (matching_postprocessing protocol) | Run |
| --- | --- | --- | --- | --- | --- | --- |
| `finetuned` (`vs_finetuned`) | **primary**: main's final embedder | `484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8` | #11, `experiments/detector_tracker_search/results/checkpoint_records.json`; confirmed by the #11 author as the checkpoint of the final demo and report evaluation | 13 / 0.9272 | 0.7156 | 2026-12-03, default expected checkpoint, no override |
| `ft_6966558f` (`vs_ft_6966558f`) | second training run of the same recipe | `6966558f406121508aa7dc669a5d1b711bb0c052d45fb6acaa457f2d8d015a5f` | the `experiments/matching_postprocessing` 2026-11-12 checkpoint (`results/runs/2026-11-12/siglip2_b_384`, model `ft_siglip2b384_s134`) | 13 / 0.9233 | 0.7146 | 2026-12-03, with `--checkpoint-sha256` (Section 6) |

Both were trained with `experiments/matching_postprocessing/train.py` on S01/S03/S04 (S02 validation, seed 0, 15 × 120 iterations, last 4 blocks unfrozen), from `google/siglip2-base-patch16-384` @ `f775b65a`. Their S02 validation mAPs differ, so they are separate training runs, not copies of the same weights. The two rows therefore show how much the travel-time results move between two trainings of the same recipe.

**The `6966558f` file is no longer on this machine.** Its rows stay in the results, but re-running them needs that file (the matching_postprocessing 2026-11-12 checkpoint, SHA-256 above); `build_inputs.py` accepts it only with `--checkpoint-sha256 6966558f…`.

Before embedding, each file was loaded into the architecture of the pinned base revision with `strict=True`: 600 of 600 keys, none missing or unexpected, every loaded tensor equal to the file, all values finite. Embedding: fp16, batch 64, RTX 2080 Ti (GPU 1), about 96 crops/s. The pipeline indexes reuse the bridge's cached detections, tracks, tracklets and crops (same cache keys), so all three runs on the pipeline evaluate the same 2,452 / 214 sightings; only the embeddings differ. The exported sighting embeddings equal the index embeddings to 1.5e-8.

### 5F.1 λ

| | S04 held-out-half mAP by λ (0 / 0.005 / 0.01 / 0.02 / 0.05 / 0.1 / 0.2) | λ (a) |
| --- | --- | ---: |
| `finetuned` (484a8006) | 0.972 / 0.972 / 0.973 / **0.975** / 0.966 / 0.934 / 0.902 | 0.02 |
| `ft_6966558f` | 0.973 / 0.971 / 0.973 / **0.974** / 0.966 / 0.934 / 0.901 | 0.02 |

Both curves are flat at about 0.97 from 0 to 0.02: S04 is a training scenario of these embedders (the bias stated in Section 2), and λ (a) is chosen on a near-saturated metric.

### 5F.2 PR #7 → bridge → fine-tuned

Δ vs None with vehicle-level 95 % intervals; * = interval excludes zero. KDE (a) uses each run's own λ (a): PR #7 0.01, bridge 0.02, both fine-tuned runs 0.02. KDE (b) = λ 0.01 for all runs (for PR #7 it is the same row as (a)). PR #7 has no predicted-tracklet rows for these sets. Within a run the intervals are paired; between runs the comparison is descriptive (different inputs or embedders).

**GT tracklets**

| Set | Run | None mAP / R1 | Range ΔmAP | Range ΔR1 | KDE (a) ΔmAP | KDE (a) ΔR1 | KDE (b) ΔmAP | KDE (b) ΔR1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S05_gt (full, 1,779 q / 337 veh) | PR #7 | 0.407 / 0.617 | +0.069* [+0.036, +0.103] | +0.079* [+0.050, +0.110] | +0.021* [+0.002, +0.041] | −0.025 [−0.053, +0.003] | (= a) | (= a) |
| | bridge | 0.420 / 0.610 | +0.060* [+0.026, +0.097] | +0.072* [+0.043, +0.105] | −0.026 [−0.053, +0.001] | −0.057* [−0.087, −0.025] | +0.032* [+0.014, +0.051] | −0.021 [−0.045, +0.004] |
| | **finetuned (484a8006)** | **0.737 / 0.836** | **−0.097*** [−0.136, −0.054] | **+0.039*** [+0.017, +0.064] | **+0.040*** [+0.027, +0.053] | +0.029* [+0.011, +0.049] | +0.039* [+0.032, +0.047] | +0.033* [+0.019, +0.047] |
| | ft_6966558f | 0.738 / 0.838 | −0.098* [−0.137, −0.054] | +0.036* [+0.013, +0.061] | +0.038* [+0.026, +0.052] | +0.031* [+0.012, +0.050] | +0.038* [+0.030, +0.045] | +0.032* [+0.020, +0.045] |
| S05_gt_f1000 (small, 96 q / 46 veh) | PR #7 | 0.631 / 0.521 | −0.185* [−0.335, −0.046] | −0.167 [−0.337, +0.000] | −0.129* [−0.217, −0.044] | −0.104 [−0.223, +0.010] | (= a) | (= a) |
| | bridge | 0.695 / 0.604 | −0.253* [−0.400, −0.113] | −0.250* [−0.410, −0.094] | −0.297* [−0.424, −0.175] | −0.292* [−0.432, −0.161] | −0.142* [−0.232, −0.061] | −0.135* [−0.253, −0.031] |
| | **finetuned (484a8006)** | **0.889 / 0.844** | −0.346* [−0.485, −0.202] | −0.354* [−0.505, −0.200] | −0.056* [−0.107, −0.013] | −0.094* [−0.174, −0.029] | −0.028 [−0.062, +0.001] | −0.052 [−0.106, +0.000] |
| | ft_6966558f | 0.884 / 0.833 | −0.341* [−0.480, −0.198] | −0.344* [−0.495, −0.190] | −0.056* [−0.096, −0.021] | −0.083* [−0.147, −0.021] | −0.028* [−0.059, −0.000] | −0.052 [−0.105, +0.000] |

**Predicted (pipeline) tracklets**

| Set | Run | None mAP / R1 | Range ΔmAP | Range ΔR1 | KDE (a) ΔmAP | KDE (a) ΔR1 | KDE (b) ΔmAP | KDE (b) ΔR1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S05_pipe (full, 1,678 q / 334 veh) | bridge | 0.387 / 0.532 | +0.049* [+0.015, +0.086] | +0.088* [+0.058, +0.119] | −0.056* [−0.083, −0.028] | −0.058* [−0.090, −0.026] | +0.004 [−0.015, +0.025] | −0.030* [−0.057, −0.002] |
| | **finetuned (484a8006)** | **0.666 / 0.736** | **−0.077*** [−0.119, −0.035] | **+0.067*** [+0.043, +0.092] | **+0.025*** [+0.012, +0.038] | +0.018 [−0.001, +0.040] | +0.033* [+0.026, +0.041] | +0.026* [+0.012, +0.042] |
| | ft_6966558f | 0.664 / 0.729 | −0.077* [−0.119, −0.035] | +0.071* [+0.045, +0.098] | +0.028* [+0.015, +0.042] | +0.032* [+0.012, +0.055] | +0.035* [+0.028, +0.043] | +0.039* [+0.024, +0.055] |
| S05_pipe_f1000 (small, 88 q / 40 veh) | bridge | 0.678 / 0.625 | −0.291* [−0.441, −0.136] | −0.284* [−0.451, −0.114] | −0.337* [−0.461, −0.209] | −0.375* [−0.517, −0.229] | −0.208* [−0.308, −0.114] | −0.227* [−0.344, −0.118] |
| | **finetuned (484a8006)** | **0.820 / 0.761** | −0.382* [−0.527, −0.230] | −0.375* [−0.528, −0.217] | −0.097* [−0.155, −0.039] | −0.102* [−0.191, −0.023] | −0.034* [−0.069, −0.007] | −0.045 [−0.102, +0.000] |
| | ft_6966558f | 0.818 / 0.761 | −0.384* [−0.529, −0.230] | −0.375* [−0.528, −0.217] | −0.107* [−0.170, −0.049] | −0.114* [−0.198, −0.035] | −0.045* [−0.082, −0.014] | −0.057* [−0.118, −0.011] |

Bounds printed as −0.000 / +0.000 round a value just below zero or exactly zero; the * follows the unrounded interval in `results/S05_results.json` (an interval that reaches zero has no *).

### 5F.3 S05 λ sweep (descriptive, policy (c); not used for selection)

| Set | Run | mAP at λ = 0 / 0.005 / 0.01 / 0.02 / 0.05 / 0.1 / 0.2 |
| --- | --- | --- |
| S05_gt_f1000 | finetuned | **0.889** / 0.880 / 0.860 / 0.832 / 0.638 / 0.428 / 0.338 |
| | ft_6966558f | **0.884** / 0.870 / 0.856 / 0.828 / 0.644 / 0.432 / 0.333 |
| S05_gt | finetuned | 0.737 / 0.763 / **0.776** / **0.776** / 0.691 / 0.574 / 0.471 |
| | ft_6966558f | 0.738 / 0.762 / **0.776** / **0.776** / 0.692 / 0.574 / 0.471 |
| S05_pipe_f1000 | finetuned | **0.820** / 0.808 / 0.786 / 0.723 / 0.551 / 0.383 / 0.278 |
| | ft_6966558f | **0.818** / 0.801 / 0.773 / 0.711 / 0.544 / 0.375 / 0.277 |
| S05_pipe | finetuned | 0.666 / 0.687 / **0.700** / 0.691 / 0.597 / 0.486 / 0.384 |
| | ft_6966558f | 0.664 / 0.687 / **0.699** / 0.692 / 0.598 / 0.485 / 0.386 |

### 5F.4 Verified facts and inferences

**Verified (stored in `results/S05_results.json`; numbers of the primary run `finetuned`)**
1. **The Range gain in mAP does not hold with the fine-tuned embedder.** On full S05, Range lowers mAP on GT (−0.097*) and on predicted tracklets (−0.077*), where the public model gained +0.060* and +0.049*.
2. **The Range gain in Rank-1 holds, smaller on GT.** Full S05: +0.039* on GT (bridge +0.072*), +0.067* on predicted (bridge +0.088*).
3. **KDE helps on full S05.** λ (a) = 0.02: +0.040* mAP on GT, +0.025* on predicted; λ (b) = 0.01: +0.039* and +0.033*. Rank-1 rises on GT with both λ; on predicted tracklets it rises with λ (b) (+0.026*) but the λ (a) interval reaches zero (+0.018 [−0.001, +0.040]).
4. **In the small scope every prior still lowers every metric.** All intervals exclude zero except KDE (b) on GT (mAP and Rank-1) and KDE (b) Rank-1 on predicted tracklets, whose intervals reach zero. KDE losses are much smaller than with the public model; Range losses are larger.
5. **The embedder dominates the input change.** None mAP on full S05: PR #7 0.407 → bridge 0.420 → fine-tuned 0.737 (GT); bridge 0.387 → fine-tuned 0.666 (predicted).
6. **λ (a) on S04 is uninformative for the fine-tuned embedders** (S04 mAP 0.97 for every λ ≤ 0.02, Section 5F.1).
7. **The two training runs agree.** The sign and significance of Range ΔmAP, Range ΔR1 and KDE (a) ΔmAP are the same for `finetuned` and `ft_6966558f` on all four S05 sets; point estimates differ by at most 0.010. They differ in significance only in three other cells, all with an interval ending next to zero: KDE (a) ΔR1 on S05_pipe (+0.018, interval reaching −0.001, vs +0.032*), KDE (b) ΔmAP on S05_gt_f1000 (upper bound +0.001 vs −0.0003) and KDE (b) ΔR1 on S05_pipe_f1000 (upper bound 0.000 vs −0.011).

**Inferred (not tested)**
- Range is a hard penalty (−10) on every candidate outside the S04 range; on full S05 it hits 38.6 % of the correct matches (Section 5). Those positives fall below every in-range candidate, so their ranks get worse and mAP, which counts every positive, drops. Rank-1 depends only on the top candidate, which Range can still fix by removing out-of-range impostors. With the public model those positives were ranked low anyway, so the penalty cost little and its removal of impostors dominated; with the fine-tuned model they were ranked high, so the penalty now costs more than it gains. This was not decomposed per query.
- KDE is a soft term (λ · log density), so it can reorder close candidates without burying positives; this fits its sign change from bridge to fine-tuned, but it was not tested.

## 5P. Post-hoc descriptive row: Range, either direction

**Post-hoc: designed on 2026-12-04, after the results of Sections 5 and 5F were known (Section 6). Descriptive only; it does not replace the primary None / Range / KDE rows, and no conclusion of Sections 5 and 5F depends on it.** Results: `results/range_either_direction.json` (not merged into `results/S05_results.json`). Code: `sym_range.py`.

**Rule.** PR #7's Range accepts a candidate when the centre-time difference d = t(gallery) − t(query) lies in the S04 range of the ordered camera pair, with its margin (10 s + 25 % of the range width), and otherwise falls back to the global gap window. "Either direction" also accepts d when −d fits that range: `range_mask(T, prior) | range_mask(T, mirror)`, with every pair range (lo, hi) mirrored to (−hi, −lo). The margin, the fallback window and the −10 penalty are unchanged. The S04 ranges are already mirror-consistent ((b, a) = −(a, b) for all 572 pairs), so where S04 saw both directions on a pair nothing changes; the rule only adds the direction S04 never showed for that pair.

**Motivation before this experiment: a structural defect of the S04 ranges.** The earlier route analysis found that S04 observes most camera pairs in one direction only: 84 % of the S04 camera pairs with a shared vehicle were seen in one direction only, with a median of one vehicle per pair (recounted on the S04 GT times used here: 240 of 286 unordered pairs, 83.9 %; median 1 vehicle). PR #7 already reported the consequences, without changing its rule (`experiments/travel_time/README.md`, facts 2–4): 324 of the 572 ordered pairs have a single example, correct pairs travelling against the S04 direction are mostly penalised, and the staggered S04 recording windows can only capture trips in the recorded order. A one-direction range rejects every trip in the other direction, whatever the travel time; the either-direction rule removes exactly this defect. **It has no parameter**: the margin, the fallback window and the penalty are PR #7's, and nothing was tuned on S04 or S05. The row stays labelled post-hoc, because it was evaluated, and this section written, after the results of Sections 5 and 5F were known.

**Why it was tried here.** On full S05 GT, Range penalises 38.6 % of the correct matches (Section 5), and with the fine-tuned embedder Range lowers mAP (Section 5F). A times-only count (no embeddings, `sym_range.py --estimate`) showed that mirroring keeps 1,732 of those 4,548 out-of-window correct pairs:

| Set | Correct pairs penalised: Range → either | Out-of-window correct pairs kept | Wrong candidates penalised: Range → either | Queries with every correct match penalised |
| --- | --- | --- | --- | --- |
| S05_gt | 38.6 % → 23.9 % | 1,732 / 4,548 (38 %) | 91.2 % → 86.4 % | 116 → 47 |
| S05_pipe | 40.1 % → 26.2 % | 1,418 / 4,082 (35 %) | 89.9 % → 85.0 % | 114 → 52 |
| S05_gt_f1000 | 46.3 % → 1.9 % | 48 / 50 (96 %) | 76.2 % → 66.1 % | 41 → 2 |
| S05_pipe_f1000 | 53.8 % → 1.9 % | 54 / 56 (96 %) | 71.8 % → 62.3 % | 43 → 2 |

All out-of-window correct pairs fall in camera pairs with a learned S04 range, none in the global-window fallback.

**Guards.** The S04 prior block equals PR #7's, and the None and Range rows recomputed by `sym_range.py` equal those of `results/S05_results.json` exactly, intervals included. The vehicle-level bootstrap draws depend only on the seed and the number of vehicles, so the either-direction intervals use the same draws as the primary rows.

**Results.** Δ vs None, vehicle-level 95 % intervals; * = interval excludes zero. KDE = λ (a) = 0.02 for both models.

| Set | Run | None mAP / R1 | Range ΔmAP | Range ΔR1 | **Either-direction ΔmAP** | **Either-direction ΔR1** | KDE ΔmAP | KDE ΔR1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S05_gt (full) | finetuned (484a8006) | 0.737 / 0.836 | −0.097* [−0.136, −0.054] | +0.039* [+0.017, +0.064] | **+0.013** [−0.022, +0.051] | **+0.061*** [+0.039, +0.084] | +0.040* [+0.027, +0.053] | +0.029* [+0.011, +0.049] |
| | bridge | 0.420 / 0.610 | +0.060* [+0.026, +0.097] | +0.072* [+0.043, +0.105] | **+0.113*** [+0.084, +0.145] | **+0.076*** [+0.052, +0.104] | −0.026 [−0.053, +0.001] | −0.057* [−0.087, −0.025] |
| S05_pipe (full) | finetuned (484a8006) | 0.666 / 0.736 | −0.077* [−0.119, −0.035] | +0.067* [+0.043, +0.092] | **+0.009** [−0.028, +0.045] | **+0.076*** [+0.055, +0.098] | +0.025* [+0.012, +0.038] | +0.018 [−0.001, +0.040] |
| | bridge | 0.387 / 0.532 | +0.049* [+0.015, +0.086] | +0.088* [+0.058, +0.119] | **+0.091*** [+0.061, +0.123] | **+0.086*** [+0.062, +0.112] | −0.056* [−0.083, −0.028] | −0.058* [−0.090, −0.026] |
| S05_gt_f1000 (small) | finetuned (484a8006) | 0.889 / 0.844 | −0.346* [−0.485, −0.202] | −0.354* [−0.505, −0.200] | **+0.026** [−0.033, +0.083] | **+0.042** [−0.031, +0.111] | −0.056* [−0.107, −0.013] | −0.094* [−0.174, −0.029] |
| | bridge | 0.695 / 0.604 | −0.253* [−0.400, −0.113] | −0.250* [−0.410, −0.094] | **+0.062*** [+0.003, +0.111] | **+0.062** [−0.010, +0.128] | −0.297* [−0.424, −0.175] | −0.292* [−0.432, −0.161] |
| S05_pipe_f1000 (small) | finetuned (484a8006) | 0.820 / 0.761 | −0.382* [−0.527, −0.230] | −0.375* [−0.527, −0.217] | **+0.033** [−0.029, +0.082] | **+0.045** [−0.033, +0.112] | −0.097* [−0.155, −0.039] | −0.102* [−0.191, −0.022] |
| | bridge | 0.678 / 0.625 | −0.291* [−0.441, −0.136] | −0.284* [−0.451, −0.114] | **+0.068** [−0.003, +0.127] | **+0.068** [−0.011, +0.141] | −0.337* [−0.461, −0.209] | −0.375* [−0.517, −0.229] |

**Verified (stored in `results/range_either_direction.json`)**
1. **With the fine-tuned embedder, either-direction Range keeps the Rank-1 gain without the mAP loss on full S05.** Rank-1: +0.061* on GT and +0.076* on predicted tracklets (Range: +0.039*, +0.067*). mAP: +0.013 and +0.009, intervals including zero (Range: −0.097*, −0.077*). It does not give a significant mAP gain; KDE remains the only prior with one (+0.040*, +0.025*).
2. **In the small scope it no longer hurts** with either model: every interval includes zero or lies above it, where Range lost 0.25–0.38 mAP.
3. **With the public model it improves on Range on full S05**: mAP +0.113* on GT and +0.091* on predicted tracklets (Range +0.060*, +0.049*).

**Limits of this row**
- It was designed after seeing which correct matches Range removes on S05, so its S05 numbers are optimistic as a test of the rule; it has no held-out evaluation.
- It assumes that travel times between two cameras are about the same in both directions; this was not checked against the road layout.
- The remaining 23.9 % of correct pairs on full S05 GT are outside the range in both directions; this row does not address them.

## 6. Changes after the plan

- **2026-12-03, fine-tuned checkpoint (owner decision).** The checkpoint available on this machine is not #11's (`484a8006…`) but `6966558f…`, the earlier SigLIP2-B 384 checkpoint of `experiments/matching_postprocessing` (Section 5F.0). It is run as a **labelled variant**, `ft_6966558f` (model `vs_ft_6966558f`), and #11's checkpoint stays the default expected value: `build_inputs.py` accepts another checkpoint only when its SHA-256 is named with `--checkpoint-sha256` and listed in `common.FINETUNED_CHECKPOINTS`. The run with `484a8006…` is added as a second row of run 3 when the file is available.
- **2026-12-03, #11's checkpoint received.** `ft_siglip2b384_s134.pt` was replaced by #11's checkpoint (SHA-256 `484a8006…` verified; epoch 13, S02 val mAP 0.9272 as in `checkpoint_records.json`). It is run as the **primary** fine-tuned row, `finetuned`, as the default expected checkpoint without any override. The `ft_6966558f` rows are kept unchanged as a second training run of the same recipe; that file is no longer on this machine. Sections 1–4 are otherwise unchanged; the λ policy of Section 2, including the stated S04 training bias, applies to the variant unchanged (it was trained on S01/S03/S04 as well).
- **2026-12-04, post-hoc descriptive row "Range, either direction" (owner request).** Designed after the results of Sections 5 and 5F were known, to test whether the Range losses come from correct matches travelling in the direction S04 never showed for their camera pair. Evaluated for `finetuned` (484a8006) and the bridge on all four S05 sets with the same intervals (Section 5P). It is labelled post-hoc everywhere, stored in its own file `results/range_either_direction.json`, and does not replace or change any primary row. PR #7's code is unchanged.

## 7. Code and reproduction

| File | Role |
| --- | --- |
| `common.py` | Sets, main's final build configuration (`build_config`), paths, accepted fine-tuned checkpoints (`FINETUNED_CHECKPOINTS`: SHA-256 → run label, source) |
| `build_inputs.py` | `index` (vehicle_search build with GT labels), `gt-crops`, `gt-embed`, `export` (to `cache/tt/`, checked against the index) |
| `evaluate_pipeline.py` | PR #7 evaluation with the λ policy of Section 2, the guards against PR #7, `--compare` |
| `results/S05_results.json` | Settings, guards, priors, λ tuning, S05 λ sweep, per-set diagnostics, results with query- and vehicle-level intervals |
| `results/time_prior_comparison.csv` | One row per model × set × condition |
| `results/comparison_pr7.json` | PR #7 → bridge → fine-tuned (every fine-tuned run present), descriptive |
| `results/builds.json` | Build records: wall time, GPU, git state, counts, cache keys, model provenance |
| `sym_range.py` | **Post-hoc** "Range, either direction" (Section 5P): `--estimate` (times only) and the descriptive row, with guards against `results/S05_results.json` |
| `results/range_either_direction.json` | **Post-hoc** descriptive row of Section 5P, per model × set, with pair statistics |

```bash
cd experiments/travel_time_pipeline
export CUDA_VISIBLE_DEVICES=<free GPU>
uv sync && (cd ../travel_time && uv sync --locked)
uv run python build_inputs.py index --set S05_pipe --embedder siglip2_b_256          # ~36 min on a 2080 Ti (detection 25 min)
uv run python build_inputs.py index --set S05_pipe_f1000 --embedder siglip2_b_256    # ~4 min
for s in S04_gt S05_gt S05_gt_f1000; do
  uv run python build_inputs.py gt-crops --set $s
  uv run python build_inputs.py gt-embed --set $s --embedder siglip2_b_256
done
for s in S04_gt S05_gt S05_gt_f1000 S05_pipe S05_pipe_f1000; do uv run python build_inputs.py export --set $s --embedder siglip2_b_256; done
uv run --project ../travel_time --locked python evaluate_pipeline.py --self-test
uv run --project ../travel_time --locked python evaluate_pipeline.py --models vs_siglip2_b_256
uv run --project ../travel_time --locked python evaluate_pipeline.py --compare
uv run --project ../travel_time --locked python sym_range.py --models vs_finetuned vs_siglip2_b_256   # post-hoc row (Section 5P)
# fine-tuned, #11's checkpoint (484a8006…): the same index / gt-embed / export commands with
#   --embedder finetuned --checkpoint <.pt>, then evaluate_pipeline.py --models vs_finetuned
# fine-tuned variant (6966558f…): additionally --checkpoint-sha256 6966558f406121508aa7dc669a5d1b711bb0c052d45fb6acaa457f2d8d015a5f,
#   then evaluate_pipeline.py --models vs_ft_6966558f
```

The index commands for `finetuned` reuse the cached detections, tracks, tracklets and crops, and recompute only the embeddings.

## 8. Limitations

- **Embedder and crop effects are mixed in PR #7 → bridge.** The bridge changes the crops (30 candidates, 512 px, 10 largest), the precision (fp16 instead of fp32) and the platform together, so the PR #7 → bridge differences are not attributed to one of them.
- **fp16 on CUDA** (vehicle_search's setting), not PR #7's fp32 on MPS.
- **The detections were computed on an RTX 2080 Ti with torch 2.10 + cu128**, not on #11's RTX 5090 laptop GPU. YOLO26x fp16 boxes may differ slightly between GPUs. For S05 c010, 50,749 boxes here against about 50,743 in the tracker_comparison C cache (torch 2.15, same GPU).
- **Few vehicles in the small scope** (40–46), and the small-scope intervals are wide.
- The other limitations of PR #7 (camera identity S04 ↔ S05 by ID, unverified frame drops, one-directional S04 ranges) apply unchanged.
