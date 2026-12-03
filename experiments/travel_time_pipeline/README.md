# Travel-time priors on main's final pipeline

This experiment re-runs the travel-time prior comparison of `experiments/travel_time` (PR #7, §9.3.6) on the inputs of main's final pipeline. PR #7's results stay unchanged in `experiments/travel_time/results/` and are the baseline here. The evaluation is PR #7's; only the inputs change.

**Status: plan written before any result (2026-12-03).** Sections 1–4 are fixed. Results will be added below them. The plan is not changed after results exist; any later change is listed in Section 6 with its date.

## 1. What changes and what stays

| | PR #7 (baseline) | This experiment |
| --- | --- | --- |
| Predicted tracklets | §9.3.2 BoT-SORT tracks, small scope only, never evaluated | main's pipeline (#11 choice): YOLO26x (score > 0.1, car/bus/truck, fp16, batch 8) → class-agnostic NMS IoU 0.40 → BoT-SORT → `vehicle_search` tracklet filter (≥ 10 frames, ≥ 50 % bottom-centre points in the ROI, not static). Detections are computed by `vehicle_search` itself. Small and full scope. |
| GT tracklets | all GT boxes of one vehicle in one camera | unchanged |
| Crops | up to 10 evenly spaced, 5 % margin, longest side 320 px | up to 30 evenly spaced candidates, 5 % margin, longest side 512 px, JPEG q92 (`vehicle_search.crops`); the **10 largest**, area-weighted mean |
| Embedder | public SigLIP2-B/16-256, fp32 | (bridge) the same public SigLIP2-B/16-256 through `vehicle_search.embedders` (fp16, batch 64); (final) the fine-tuned SigLIP2-B/16-384 of #11, SHA-256 `484a8006…` |
| Labels of predicted tracklets | per-frame Hungarian IoU ≥ 0.3, majority id, ≥ max(3, 50 %) of in-span frames | the same rule, from `vehicle_search/gt.py` |
| Priors, conditions, metrics, bootstrap | None / Range / KDE; S04 GT prior; Rank-1, Recall@5, mAP; 2,000 paired resamples (query- and vehicle-level), seed 0 | unchanged: the functions of `experiments/travel_time/evaluate.py` are imported and called, not copied or modified, in that directory's locked environment |

The S04 prior (range, KDE, global window) and the time check must equal those stored in PR #7's `results/S05_results.json`, or the evaluation stops. Neither depends on the embeddings.

Three runs give a chain from PR #7's inputs to the final inputs:

1. **PR #7**: public SigLIP2-B/256 on PR #7 crops (stored results).
2. **Bridge**: the same public model on the pipeline crops and pipeline tracklets. Compared with run 1, this isolates the crop and tracker change.
3. **Fine-tuned**: the fine-tuned SigLIP2-B/384 on the same inputs as run 2. Compared with run 2, this isolates the embedder. It needs the checkpoint and is not run yet.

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

Run on 2026-12-03 (evaluation at 17:53 UTC; Sections 1–4 were last written at 17:18 UTC). Host cuda2.cims.nyu.edu, RTX 2080 Ti (GPU 1), fp16. The fine-tuned run (Section 1, run 3) is **not run yet**: the checkpoint is not on this machine.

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

## 6. Changes after the plan

None. Sections 1–4 are unchanged since the evaluation ran.

## 7. Code and reproduction

| File | Role |
| --- | --- |
| `common.py` | Sets, main's final build configuration (`build_config`), paths, checkpoint SHA-256 |
| `build_inputs.py` | `index` (vehicle_search build with GT labels), `gt-crops`, `gt-embed`, `export` (to `cache/tt/`, checked against the index) |
| `evaluate_pipeline.py` | PR #7 evaluation with the λ policy of Section 2, the guards against PR #7, `--compare` |
| `results/S05_results.json` | Settings, guards, priors, λ tuning, S05 λ sweep, per-set diagnostics, results with query- and vehicle-level intervals |
| `results/time_prior_comparison.csv` | One row per model × set × condition |
| `results/comparison_pr7.json` | PR #7 → bridge (→ fine-tuned), descriptive |
| `results/builds.json` | Build records: wall time, GPU, git state, counts, cache keys, model provenance |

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
# fine-tuned (needs the checkpoint): the same commands with --embedder finetuned --checkpoint <.pt>, then --models vs_finetuned
```

The index commands for `finetuned` reuse the cached detections, tracks, tracklets and crops, and recompute only the embeddings.

## 8. Limitations

- **Embedder and crop effects are mixed in PR #7 → bridge.** The bridge changes the crops (30 candidates, 512 px, 10 largest), the precision (fp16 instead of fp32) and the platform together, so the PR #7 → bridge differences are not attributed to one of them.
- **fp16 on CUDA** (vehicle_search's setting), not PR #7's fp32 on MPS.
- **The detections were computed on an RTX 2080 Ti with torch 2.10 + cu128**, not on #11's RTX 5090 laptop GPU. YOLO26x fp16 boxes may differ slightly between GPUs. For S05 c010, 50,749 boxes here against about 50,743 in the tracker_comparison C cache (torch 2.15, same GPU).
- **Few vehicles in the small scope** (40–46), and the small-scope intervals are wide.
- The other limitations of PR #7 (camera identity S04 ↔ S05 by ID, unverified frame drops, one-directional S04 ranges) apply unchanged.
