# Matching literature comparison — November 30, 2026

[Verified W&B comparison run](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f/runs/w158c54z)

| Protocol | Value |
| --- | --- |
| Inputs | Frozen fine-tuned embeddings; 450 S02 and 1,779 S05 GT tracklets |
| Selection | 180 S02 grid evaluations across four backbones; parameters frozen before opening S05 |
| Comparisons | 28 primary S05 comparisons + 8 unknown-query-camera controls + 4 shared-diffusion controls |
| Scoring | Original C5 evaluator; all same-camera candidates excluded at scoring time |
| Runtime | Mac CPU, float64, 4 threads; no new backbone training |
| Timing | Median of 3 repeats; all 1,779 queries and gallery preparation; excludes embedding extraction and metric evaluation |
| Checks | Five focused tests; official Cheb-GR numerical parity; independent metric replay; deterministic repeated scores |

## S05 mAP / Rank-1 (%)

| Method | SigLIP2-B 384 | SigLIP2-B 256 | CLIP-ReID | DINOv3-B (timm) |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 71.46 / 81.39 | 68.13 / 79.76 | 41.33 / 65.99 | 42.89 / 69.14 |
| DBA | 74.01 / 80.83 | 70.28 / 79.09 | 42.57 / 66.78 | 41.63 / 64.59 |
| Cross-camera DBA | 75.41 / 82.07 | 71.94 / 79.60 | 43.58 / 67.17 | 44.94 / 66.67 |
| Camera mean | 75.02 / 83.59 | 71.27 / 81.06 | 43.47 / 66.55 | 50.10 / 73.92 |
| Camera mean + cross-camera DBA | 77.18 / 83.02 | 71.94 / 79.60 | 46.66 / 69.65 | 54.06 / 74.48 |
| Cheb-GR | 71.99 / 81.34 | 69.33 / 80.10 | 43.52 / 65.15 | 43.43 / 69.20 |
| Graph diffusion | 74.67 / 82.24 | 71.67 / 80.61 | 44.78 / 65.88 | 39.42 / 65.32 |

The SigLIP2-B 256 combination selects correction strength 0 on S02, so it equals cross-camera DBA. These comparisons reuse the original backbone adapters and training seeds.

## SigLIP2-B 384: accuracy and matching time

| Method | mAP (%) | Rank-1 (%) | Seconds / 1,779 queries |
| --- | ---: | ---: | ---: |
| Cosine | 71.46 | 81.39 | 0.033 |
| DBA | 74.01 | 80.83 | 0.223 |
| Cross-camera DBA | 75.41 | 82.07 | 0.263 |
| Camera mean | 75.02 | 83.59 | 0.042 |
| Camera mean + cross-camera DBA | 77.18 | 83.02 | 0.263 |
| Cheb-GR | 71.99 | 81.34 | 0.519 |
| Graph diffusion | 74.67 | 82.24 | 0.864 |
| Camera mean, query camera unknown | 73.88 | 82.24 | 0.042 |
| Camera mean + cross-camera DBA, query camera unknown | 76.69 | 82.46 | 0.265 |

## What explains the results

| Finding | Measured evidence | Interpretation / limit |
| --- | --- | --- |
| Camera correction helps | SigLIP2-B 384 cross-camera top-5 neighbor purity rises from 62.65% to 63.83% at the selected combination strength. Camera mean alone fixes 70 first matches and breaks 31 versus cosine. | The camera-conditioned transformation improves retrieval in this protocol. The visual source of the camera offset was not isolated. |
| Highest measured mAP differs from highest Rank-1 | Camera mean + cross-camera DBA: 77.18 / 83.02. Camera mean alone: 75.02 / 83.59. | Use the combination for overall retrieval ranking; camera mean alone has the strongest first-result accuracy among the tested 384 configurations. |
| Cheb-GR helps only slightly | SigLIP2-B 384: 71.99 / 81.34. First-round non-self-tracklet graph edges have 66.73% identity purity; 11.24% of nodes have no external-tracklet neighbor. | Adaptive neighborhoods retain incorrect edges and leave some nodes without additional evidence. Adaptivity does not guarantee identity correctness. |
| Large diffusion neighborhoods hurt DINO | The selected k=50/kq=25 graph has only 9.53% same-ID gallery neighbors; 78.56% of seed weight goes to wrong IDs. | Both the selected neighborhood size and embedding geometry contribute to contamination. These counts describe the selected graph, not all DINO configurations. |
| Shared diffusion control | DINO selected diffusion: 39.42 / 65.32; fixed k=5/kq=5/alpha=0.5: 44.63 / 64.98; cosine: 42.89 / 69.14. | Reducing neighbor and seed counts recovers mAP, but Rank-1 remains below cosine. This is a diagnostic, not a newly selected DINO configuration. |
| Unknown query camera | Fixed-strength global-query/per-camera-gallery correction + DBA: 76.69 / 82.46 for SigLIP2-B 384. | The mAP improvement survives removing query camera metadata. The query is still a video crop; this is not an independently photographed query evaluation. |

## Uncertainty on the strongest 384-model configurations

| Method vs cosine | mAP delta, percentage points | 95% vehicle-ID bootstrap interval | Rank-1 delta, percentage points | 95% vehicle-ID bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| Camera mean | +3.56 | [+2.90, +4.20] | +2.19 | [+1.07, +3.39] |
| Camera mean + cross-camera DBA | +5.72 | [+4.70, +6.69] | +1.63 | [+0.05, +3.21] |
| Camera mean + cross-camera DBA, query camera unknown | +5.23 | [+4.26, +6.20] | +1.07 | [-0.44, +2.64] |

Bootstrap uses 1,000 paired resamples of whole vehicle IDs, seed 0. Intervals are conditional on this training run and selected configurations.

## Success and failure cases

![Corrected and regressed first matches](cases.png)

Rows: vehicle 666 is corrected from vehicle 401 to the true 666; pickup 478 is incorrectly replaced by pickup 443; DINO diffusion replaces SUV 481 with police SUV 363. Candidate IDs and camera IDs come from GT; colors and model resemblance are visual observations, not measured causes. Case indices and before/after candidates are in summary.json.

## Parameters and scope

| Component | Implementation scope |
| --- | --- |
| Camera mean | Gallery means are computed per camera over tracklet vectors. Only correction strength is selected on S02. This is one component inspired by the AI City 2021 solution, not its complete ensemble/UDA system. |
| Cross-camera DBA | Original S02-selected C5 k/alpha; gallery vector itself retained; additional neighbors come from other cameras. |
| Cheb-GR | Symmetric query+gallery graph matching the pinned official numerical function. It is transductive and includes the query's own gallery tracklet. |
| Diffusion | DEx Eqs. 9–10 adapted to a gallery-only symmetric union kNN graph, cubic cosine kernel and L1-normalized top-kq seeds; 25 iterations. No full DEx ensemble or multiscale extraction. |
| Transfer limits | GT tracklets have one tracklet per camera/identity. Tracker fragmentation, external-query photos and viewpoint-specific error rates require separate evaluation. No front/rear failure attribution is established here. |

## Reproduce

From the repository root, enter the experiment directory and sync its locked environment:

```bash
cd experiments/matching_postprocessing
uv sync --locked --extra tracking
```

Reuse the frozen packs at `/scratch/wk2376/cv-matching-analysis-20261119/packs` on NYU Torch, or build local packs from the original fine-tuning outputs and crop indexes:

```bash
uv run --locked --extra tracking python analyze_matching.py \
  --prepare /path/to/original-finetune-runs \
  --indices /path/to/crops_train_eval \
  --packs cache/analysis-20261119/packs
```

The original Torch run root is `/scratch/wk2376/cv-matching-20261112`; the prepared matching indexes are in `/scratch/wk2376/cv-matching-analysis-20261119/indices`. Pack and source-embedding hashes are recorded in the result JSON files.

For the optional official-source parity check, clone the public repository and pin the inspected commit:

```bash
git clone https://github.com/Jinxi-Yang-WHU/Fast-GCR.git cache/research-20261130/Fast-GCR
git -C cache/research-20261130/Fast-GCR checkout a3f67722b7c87fe3c4f1e0b80055b9487875a3ad
```

```bash
uv run --locked --extra tracking python -m unittest test_research_matching -v
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  uv run --locked --extra tracking python research_matching.py \
  --packs cache/analysis-20261119/packs \
  --out results/matching-literature-20261130
```

The standalone `--log-only` command uploads completed results without recomputing them:

```bash
WANDB_ENTITY=wk2376-new-york-university WANDB_PROJECT=nyu-cv-project-26f \
  uv run --locked --extra tracking python research_matching.py \
  --out results/matching-literature-20261130 --log-only
```

[Primary sources and Hugging Face review](../matching-research-20261130.md) · [S02 selections](selection.json) · [S05 metrics, diagnostics and cases](summary.json)
