# Matching post-processing (§9.3.5)

Re-run the C5 grid on CityFlowV2 ground-truth tracklets. Every method uses the same crop embeddings. Choose each method's settings by S02 mAP and evaluate those settings on S05.

## Run

From the repository root on this branch, create a separate checkout for the original crop extractor, Re-ID model adapter, k-reciprocal implementation and result JSON.

```bash
git fetch origin poc/sam-and-yolo-pipeline
git worktree add --detach ../minkyu-reference f38b08f1c3fde08a8684129b99eee6343d97b733
SOURCE="$(cd ../minkyu-reference && pwd)"
DATASET="$(cd dataset && pwd)"

cd experiments/matching_postprocessing
uv sync --locked
# Skip the link if the original checkout already has the dataset in place.
ln -s "$DATASET" "$SOURCE/dataset"
uv run --locked python "$SOURCE/experiments/exp4a_extract_crops.py" \
  --scen S02 S05 --k 10 --out "$PWD/cache/crops_gt"
uv run --locked python reproduce.py --source "$SOURCE" --crops "$PWD/cache/crops_gt" \
  --model siglip2_b --device cuda --dtype float16 --out results/siglip2-base.json
```

Reuse the reference checkout if it already exists. On Apple Silicon, use `--device mps` for `siglip2_b` and `clipreid_pt_c05`. The public models use pinned revisions. To run the public vehicle-specific SigLIP2-ReID model, use `uv run --locked --extra onnx` with `--model siglip2_reid --device cuda --dtype float32`. The ONNX model also supports `--device cpu`.

To use an original project checkpoint, place `ft_siglip2b_s134.pt` or `ft_clipreid_s134.pt` in `$SOURCE/experiments/weights/` and pass the matching `--model` name. The embedding cache keys include the actual crop images, indexes, inference settings and locked environment. The updated cache key requires one fresh embedding pass. Pass a fresh `--cache` directory to measure embedding time again.

The runner calls the reference `exp4b_embed.py` and `alt4_matching.py`. It applies `compat.patch` to a temporary copy to select the device and pinned weights and run C5 on the supplied crops and embeddings. The C5 scoring and parameter grid come from the reference script.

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
