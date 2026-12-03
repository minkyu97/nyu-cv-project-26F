# November 19 C5 neighbor audit

[Current comparison tables](../../README.md). This file preserves the historical audit and its original conclusions.

All score pairs below are S05 mAP / Rank-1 in percent. Each run uses the frozen embeddings from the November 12 experiment, the same 1,779 GT tracklets and cross-camera scoring. Existing C5 settings stay fixed. New neighbor-count and blend settings use S02 selection.

## Matching methods after fine-tuning

| Method | SigLIP2-B 384 | SigLIP2-B 256 | CLIP-ReID | DINOv3-B (timm) |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 71.46 / 81.39 | 68.13 / 79.76 | 41.33 / 65.99 | 42.89 / 69.14 |
| centering | 71.17 / 81.56 | 67.91 / 80.04 | 41.46 / 65.82 | 43.71 / 69.70 |
| alphaQE | 72.77 / 80.78 | 69.94 / 80.27 | 42.87 / 66.55 | 42.20 / 68.13 |
| DBA | 74.01 / 80.83 | 70.28 / 79.09 | 42.57 / 66.78 | 41.63 / 64.59 |
| k-reciprocal | 73.82 / 80.33 | 70.96 / 79.82 | 43.35 / 65.26 | 43.92 / 67.34 |

## Additional controlled comparisons

| Fine-tuned SigLIP2-B 384 | S05 mAP | S05 Rank-1 |
| --- | ---: | ---: |
| Cosine | 71.46% | 81.39% |
| Original DBA, k=5 | 74.01% | 80.83% |
| DBA with neighbors from other cameras, k=5 | 75.41% | 82.07% |
| DBA, k=3, selected by S02 Rank-1 | 74.10% | 82.52% |
| Original alphaQE, k=5 | 72.77% | 80.78% |
| alphaQE with own gallery tracklet excluded | 71.26% | 77.97% |

The camera restriction keeps the gallery vector itself and takes its five additional neighbors from other cameras. It uses camera IDs during gallery augmentation. In this GT gallery, each identity has one tracklet per camera, so another same-camera tracklet belongs to a different vehicle. The restricted DBA fixes 45 first matches and breaks 23 relative to original DBA. Neighbor identity purity increases from 59.90% to 62.65%.

## Why the same method helps one model and hurts another

| Backbone | Top-2 gallery neighbor purity before training | After training |
| --- | ---: | ---: |
| SigLIP2-B 384 | 49.10% | 72.85% |
| SigLIP2-B 256 | 47.05% | 71.14% |
| CLIP-ReID | 46.80% | 55.51% |
| DINOv3-B (timm) | 9.39% | 52.19% |

Purity excludes the gallery vector itself and measures the fraction of neighbors with the same GT vehicle ID. The GT IDs explain the results after retrieval. They do not choose neighbors or tune parameters.

| Method | Operation | What the experiment shows |
| --- | --- | --- |
| Cosine | Compare the original query and gallery vectors. | Fine-tuning improves vehicle separation. For SigLIP2-B 384, mean cross-camera cosine is 0.902 for positives and 0.791 for negatives before training, versus 0.729 and 0.225 after training. |
| Mean-centering | Subtract the gallery mean and normalize again. | Generic SigLIP2-B improves from 40.85% to 42.09% mAP. Fine-tuned SigLIP2-B 384 changes from 71.46% to 71.17%. The generic vectors share a larger common direction, with gallery-mean norm 0.909 before training and 0.508 after training for the 384 model. The specific visual origin of this shared direction is unmeasured. |
| alphaQE | Move the query toward its nearest gallery vectors, weighted by similarity cubed. | Incorrect neighbors can move the query toward another vehicle. For the 384 model, increasing k from 2 to 20 at full strength changes mAP from 73.26% to 66.82% and Rank-1 from 81.90% to 73.92%. |
| DBA | Average each gallery vector with nearby gallery vectors. | The original 384-model DBA improves AP for 880 queries and reduces AP for 568. It fixes 75 first matches and breaks 85, producing higher mAP and lower Rank-1. |
| k-reciprocal | Re-rank using mutual neighbor relationships and Jaccard distance, blended with the original distance. | For the 384 model, mAP improves by 2.36 percentage points while Rank-1 falls by 1.07 points. Neighbor agreement helps several true matches rise together, but can also reinforce a visually similar wrong cluster. |

## Retrieved examples

![Query and retrieved vehicle crops](retrieval-cases.png)

| Query | Observed change with original DBA |
| --- | --- |
| Vehicle 460, c026 | The true match in c027 moves from rank 10 to rank 1. AP rises from 0.100 to 1.000. |
| Vehicle 478, c027 | The correct pickup in c028 moves from rank 1 to rank 3. A different pickup, ID 443, takes ranks 1 and 2. The correct candidate receives 53.34% of its augmentation weight from other IDs. |
| Vehicle 447, c024 | Rank-1 becomes incorrect, but four correct sightings occupy ranks 2–5. AP rises from 0.397 to 0.619. |

## Evaluation details

The original protocol excludes the query camera when scoring, but retains the query’s own gallery tracklet while choosing expansion neighbors. It is present in every top-k expansion set for fine-tuned SigLIP2-B 384. Removing that tracklet changes alphaQE from 72.77% / 80.78% to 71.26% / 77.97%. This sensitivity matters when applying the method to a new external query photo.

As an explanatory control, removing incorrect-ID neighbors with GT labels gives the 384-model DBA 81.67% mAP and 90.11% Rank-1. This control uses ground-truth identities. The tested camera restriction and blend settings use camera metadata and similarities.

These are exploratory S05 analyses using GT tracklets. DINOv3-B uses the timm checkpoint’s average pooling at 256 pixels. No front/rear labels were used, so the analysis quantifies neighbor contamination and ranking changes without attributing all failures to viewpoint.

## Reproduce

Generate compact features from the original crop embeddings, then run the analysis with the locked experiment environment. The packing step verifies index and embedding hashes against the recorded experiment.

```bash
uv sync --locked
uv run --locked python analyze_matching.py \
  --prepare /path/to/cv-matching-20261112 --indices /path/to/crops_gt \
  --packs cache/analysis-20261119/packs
uv run --locked python analyze_matching.py \
  --packs cache/analysis-20261119/packs --out cache/analysis-20261119/output \
  --summary cache/c5-analysis-summary.json
```

The analysis replays all 40 original model/phase/method combinations, checks 120 scores against the saved records and the independent evaluator, and evaluates six neighbor counts with three blend strengths on both S02 and S05.

Use `uv sync --locked --extra tracking` and append `--wandb` to also record the analysis. [Verified W&B tables and retrieval examples](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f/runs/bxv6etm5)

## Method sources

- [Radenovic et al., Fine-tuning CNN Image Retrieval with No Human Annotation](https://arxiv.org/abs/1711.02512) introduces similarity-weighted alphaQE.
- [Gordo et al., Attention-Based Query Expansion Learning](https://arxiv.org/abs/2007.08019) discusses query drift from incorrect neighbors and database-side augmentation.
- [Zhong et al., Re-ranking Person Re-identification with k-reciprocal Encoding](https://arxiv.org/abs/1701.08398) defines the mutual-neighbor and Jaccard-distance method.
