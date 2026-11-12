# Matching post-processing (§9.3.5)

Re-run the C5 grid on CityFlowV2 ground-truth tracklets. Every method uses the same crop embeddings. Choose each method's settings by S02 mAP and evaluate those settings on S05.

## Run

From the repository root on this branch, enter the experiment directory. Generate the ground-truth crops once, then run a comparison. The commands below use the team dataset layout and write to `cache/crops_gt` and `cache/matching-results.json`.

```bash
cd experiments/matching_postprocessing
./run.sh crops
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model siglip2_b --device mps
```

Reuse an existing crop directory by passing `--crops /absolute/path/to/crops` to the comparison command. Set `CITYFLOW_DATASET` to the absolute dataset path for crop extraction if the data is elsewhere. Use a new `--out` directory to regenerate crops. Use `--device cuda` on NVIDIA GPUs, or `--device cpu --dtype float32` on CPU.

Run the vehicle-specific ONNX checkpoint with `./run.sh onnx --device cuda` or `./run.sh onnx --device cpu`. For a team fine-tuned checkpoint, place `ft_siglip2b_s134.pt` or `ft_clipreid_s134.pt` in `cache/weights/` or pass `--weights /absolute/path/to/weights`, then select the corresponding `--model`.

To test the public [SigLIP2-B NaFlex checkpoint](https://huggingface.co/google/siglip2-base-patch16-naflex), which keeps the native crop aspect ratio within a 256-patch budget, use the same crops and C5 protocol.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model siglip2_b_naflex --device mps \
  --out cache/siglip2-base-naflex.json
```

The embedding cache keys include the actual crop images, indexes, inference settings, model revisions and locked environment. Pass a fresh `--cache` directory for a new timing measurement.

## Code and reference

The local experiment is adapted from [`f38b08f`](https://github.com/minkyu97/nyu-cv-project-26F/tree/f38b08f1c3fde08a8684129b99eee6343d97b733). The `run.sh` commands use the same locked environment as direct `uv run --locked` calls.

- [`extract_crops.py`](extract_crops.py) preserves the crop and index format of `exp4a_extract_crops.py`.
- [`embed.py`](embed.py) uses the supported adapters from `reid_models.py` and `exp4b_embed.py`, plus the new public NaFlex checkpoint.
- [`evaluate.py`](evaluate.py) implements the C5 scoring and parameter grid from `alt4_matching.py` and `rerank.py`.
- [`reproduce.py`](reproduce.py) manages the cache and records observed scores and available deltas against [the frozen reference metrics](results/reference-metrics.json).

## Protocol

- Query with the largest-area crop per tracklet. Represent each gallery tracklet by an L2-normalized, box-area-weighted average of up to 10 crop embeddings.
- Compare cosine, mean-centering, alpha query expansion (αQE), database-side augmentation (DBA) and k-reciprocal re-ranking. Preserve the reference grid and first-best tie break on S02.
- Keep the reference's full-gallery neighborhoods for post-processing. Exclude the query camera when scoring Rank-1, Recall@5 and mAP. Use queries with at least one positive in another camera.
- Compare the identical model and `C5` keys in the original `alt4_matching_S02_S05.json`. For public CLIP-ReID and SigLIP2-ReID, the reference is the rounded S05 mAP table in §9.3.5 of `REPORT.md`. Keep S02/S05 metrics, selected parameters and available deltas in the result JSON.

## Reproduction results

Public `siglip2_b`, Apple M1 Pro with MPS and FP16. The run used 450 S02 and 1,779 S05 tracklets (4,199 and 17,158 crops). For each cell, the original value comes first.

| Method | S05 Rank-1 | S05 Recall@5 | S05 mAP |
| --- | ---: | ---: | ---: |
| Cosine | 59.70% → 59.53% | 76.56% → 75.89% | 41.04% → 40.52% |
| Mean-centering | 61.05% → 60.76% | 76.78% → 76.56% | 42.30% → 41.87% |
| αQE | 58.57% → 57.95% | 72.29% → 72.40% | 39.70% → 39.10% |
| DBA | 57.90% → 56.94% | 73.13% → 73.30% | 39.95% → 39.38% |
| k-reciprocal | 58.52% → 58.23% | 74.87% → 75.10% | 41.43% → 41.17% |

All five methods selected the same S02 parameters as the reference. The largest S05 difference was 0.96 percentage points (DBA Rank-1). On S02, cosine Rank-1 was 68.22% in the reference and 64.89% in the rerun. The C5 evaluator returned identical results to the original when given the same embeddings and parameters (30 metric checks). The cause of the difference between the independently generated embeddings was not isolated.

On S05, mean-centering improved the public base model's mAP by 1.35 percentage points over cosine. k-reciprocal improved mAP by 0.65 points and reduced Rank-1 by 1.29 points. The original project's fine-tuned SigLIP2-B and CLIP-ReID rows require their original checkpoints.

[Full S02/S05 metrics and parameter choices](results/siglip2-base.json)

### Public CLIP-ReID

The public CLIP-ReID checkpoint ran on MPS with FP16. The original report rounded mAP to three decimal places.

| Method | S05 mAP, original | S05 mAP, rerun |
| --- | ---: | ---: |
| Cosine | 32.20% | 32.13% |
| Mean-centering | 32.60% | 32.66% |
| αQE | 32.40% | 32.42% |
| DBA | 32.70% | 32.44% |
| k-reciprocal | 34.90% | 34.92% |

k-reciprocal increased mAP by 2.80 percentage points over cosine in the rerun. All five values are within 0.26 points of the original table. [Full metrics](results/clip-reid.json)

### Public SigLIP2-ReID

The public NaFlex checkpoint ran with the ONNX CUDA provider in FP32 on NVIDIA L40S. The original report rounded mAP to three decimal places.

| Method | S05 mAP, original | S05 mAP, rerun |
| --- | ---: | ---: |
| Cosine | 67.60% | 67.48% |
| Mean-centering | 67.50% | 67.45% |
| αQE | 69.10% | 69.21% |
| DBA | 69.90% | 69.64% |
| k-reciprocal | 70.50% | 70.42% |

k-reciprocal changed S05 mAP by +2.95 percentage points versus cosine. The largest mAP difference from the original table was 0.26 points. [Full metrics](results/siglip2-reid-l40s.json)

Regenerating the 21,357 crop JPEGs and both index files with the locked environment matched the run inputs byte for byte. Re-evaluating the cached MPS embeddings from the regenerated crop indexes also reproduced both public PyTorch result JSON files byte for byte.

### Public SigLIP2-B NaFlex

Both base checkpoints use the same 21,357 CityFlow crops, the same C5 grid, and MPS FP16. NaFlex uses up to 256 patches with the native crop aspect ratio. This compares two checkpoints and their input pipelines.

| Model and method | S05 Rank-1 | S05 mAP |
| --- | ---: | ---: |
| SigLIP2-B 256, cosine | 59.53% | 40.52% |
| SigLIP2-B NaFlex, cosine | 59.92% | 40.80% |
| SigLIP2-B 256, mean-centering | 60.76% | 41.87% |
| SigLIP2-B NaFlex, mean-centering | 60.65% | 41.90% |

The gain is small, and the mean-centered Rank-1 is slightly lower. Keep the existing base checkpoint as the default. [NaFlex results](results/siglip2-base-naflex-mps.json)

### Alternative gallery and query matching

Run the original five methods and three additional variants on the same 21,357 crops. The query is still one image. Select each variant's settings by S02 mAP and freeze those settings on S05.

- **Uniform gallery.** Average the gallery crops with equal weights. The cosine baseline weights larger boxes more heavily.
- **Top-crop gallery.** Score each tracklet using its best matching crops for this query. Select the number of crops from 1, 3 or 5 on S02. The score uses every available crop when a tracklet has fewer than the selected count.
- **Cross-camera QE.** Expand the query with neighbors from other cameras. Use the original αQE parameter grid. All methods still score only cross-camera matches.

```bash
# Generate crops once per checkout.
./run.sh crops
for model in siglip2_b siglip2_b_naflex clipreid_pt_c05; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model "$model" --device mps \
    --extended --out "cache/extended-${model}.json"
done
uv run --locked python -m unittest -v
```

S05 mAP with public checkpoints and ground-truth tracklets.

| Model | Cosine | Uniform gallery | Top-crop gallery | Cross-camera QE | Highest original method |
| --- | ---: | ---: | ---: | ---: | ---: |
| SigLIP2-B 256 | 40.87% | 37.28% | 40.83% | 39.74% | 42.09% (centering) |
| SigLIP2-B NaFlex | 40.80% | 37.74% | 40.57% | 40.00% | 41.90% (centering) |
| CLIP-ReID | 32.13% | 29.80% | 32.75% | 31.43% | 34.92% (k-reciprocal) |

Top-crop gallery improved S02 mAP on all three checkpoints. On S05 it improved over cosine only for CLIP-ReID, by 0.62 percentage points in mAP and 0.79 in Rank-1. Use the per-model files for Rank-1, Recall@5 and the selected settings. This experiment uses all viewpoints in the crop index. Viewpoint-specific scores would require front/rear labels.

SigLIP2-B 256 and CLIP-ReID were encoded again from the same indexed crops. The fresh CLIP-ReID embeddings matched the archived files exactly. The fresh SigLIP2-B 256 embeddings differ from the older archive, moving S05 cosine mAP from 40.52% to 40.87%. The earlier and current encoder adapters produced identical outputs on a 64-crop sample per model with the pinned environment. The source of the older SigLIP2-B 256 embedding difference remains unresolved. Repeating the extended runs with the same inputs produced identical JSON files. The default five methods and the matching rows in the extended run agreed exactly on all three checkpoints.

[SigLIP2-B 256](results/extended-siglip2-base.json) · [SigLIP2-B NaFlex](results/extended-siglip2-naflex.json) · [CLIP-ReID](results/extended-clip-reid.json)

### Encoder fusion and a local SigLIP2-ReID run

Use the same 450 S02 and 1,779 S05 ground-truth tracklets and the same single-photo query. Score a weighted pair of embeddings and test k-reciprocal re-ranking on the selected pair. The pair, weight and centering option are selected by S02 mAP. The pairwise weight grid is 0.10, 0.25, 0.50, 0.75 and 0.90. A separate candidate subtracts a gallery density penalty based on nearby gallery vectors from other cameras. The penalty uses gallery embeddings and camera IDs, which are available before a query. [AI City ensembling study](https://arxiv.org/abs/2105.09701) · [Local-scaling paper](https://arxiv.org/abs/1710.04087)

Run the pinned DINOv2-S checkpoint as a generic model and the published PyTorch SigLIP2-ReID bundle on MPS. The latter uses the same resize, affine neck, normalization and projection as the ONNX checkpoint. Its training-data overlap with CityFlow is unknown. [DINOv2-S checkpoint](https://huggingface.co/facebook/dinov2-small) · [SigLIP2-ReID checkpoint](https://huggingface.co/occurra/vehicle_reid_siglip2_naflex_512d)

Generate crops once, then create a run manifest for each checkpoint.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for model in siglip2_b siglip2_b_naflex clipreid_pt_c05 dinov2_s siglip2_reid_torch; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model "$model" --device mps \
    --out "cache/fusion-input-${model}.json"
done
reports=(cache/fusion-input-siglip2_b.json cache/fusion-input-siglip2_b_naflex.json \
  cache/fusion-input-clipreid_pt_c05.json cache/fusion-input-dinov2_s.json)
uv run --locked python fusion.py --reports "${reports[@]}" --out cache/fusion-base-models.json
uv run --locked python fusion.py --reports "${reports[@]}" \
  cache/fusion-input-siglip2_reid_torch.json --out cache/fusion-with-reid.json
```

The fusion runner also accepts earlier manifests with crop and embedding checksums. It verifies the crop files and both indexes, then checks each saved embedding array before scoring.

To check the two checkpoint formats on 32 crops with mixed aspect ratios and measure local throughput, run the opt-in test below. Timing uses the same 96 timed crops in three batches of 32, one warm-up batch and two passes in opposite model orders. It includes image preprocessing and inference.

```bash
CITYFLOW_REID_CROPS=cache/crops_gt CITYFLOW_REID_TIMING=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked --extra onnx python -m unittest test_reid_formats -v
```

#### S05 results

| Checkpoint and method | Rank-1 | Recall@5 | mAP |
| --- | ---: | ---: | ---: |
| SigLIP2-B NaFlex, centering | 60.65% | 77.12% | 41.90% |
| NaFlex + CLIP-ReID, weighted fusion | 69.48% | 82.12% | 49.23% |
| NaFlex + CLIP-ReID, fusion + k-reciprocal | 68.58% | 80.44% | 50.92% |
| DINOv2-S CLS, k-reciprocal | 6.63% | 16.69% | 2.61% |
| SigLIP2-ReID PyTorch, cosine | 76.84% | 89.43% | 67.60% |
| SigLIP2-ReID PyTorch, gallery density penalty | 77.07% | 90.73% | 68.28% |
| SigLIP2-ReID PyTorch, DBA | 77.74% | 90.67% | 69.67% |
| SigLIP2-ReID PyTorch, k-reciprocal | 76.34% | 89.04% | 70.36% |
| SigLIP2-ReID + CLIP-ReID, fusion + k-reciprocal | 76.17% | 89.21% | 69.73% |
| SigLIP2-ReID ONNX on L40S, k-reciprocal | 76.34% | 89.15% | 70.42% |

The two weaker checkpoints complement each other. S02 chose equal weights and centering for NaFlex + CLIP-ReID, and re-ranking lifted S05 mAP by 9.02 percentage points over NaFlex centering. With the specialized model available, S02 chose equal weights for SigLIP2-ReID + CLIP-ReID without centering. Its S05 mAP after re-ranking was 0.62 points below the specialized checkpoint alone. Among the specialized model's methods, DBA had the highest Rank-1 and k-reciprocal had the highest mAP.

The local PyTorch FP16 run processed all 21,357 crops at about 59 crops/s. On the same Mac and the same timed sample, ONNX CPU FP32 measured 8.19 crops/s and PyTorch MPS FP16 measured 59.97 crops/s. The format test measured a maximum absolute FP32 error of 0.00000325 and a minimum FP16 cosine similarity of 0.99998152. The Mac and L40S chose identical settings for the five original methods. Their S05 mAP values differed by at most 0.13 percentage points.

A second fresh DINOv2-S run reproduced both embedding arrays byte for byte. The native SigLIP2-ReID run and both fusion sweeps reproduced their scores on repeat. The fusion runner rejected a mismatched embedding checksum.

[DINOv2-S results](results/dinov2-small-mps.json) · [Local SigLIP2-ReID](results/siglip2-reid-mps.json) · [Fusion without the specialized checkpoint](results/fusion-base-models.json) · [Fusion with the specialized checkpoint](results/fusion-with-reid.json)
