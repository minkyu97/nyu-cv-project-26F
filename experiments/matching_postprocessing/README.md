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

On Apple Silicon, use `--device mps`. The public SigLIP2-B run downloads a pinned model revision. To use an original project checkpoint, place `ft_siglip2b_s134.pt` or `ft_clipreid_s134.pt` in `$SOURCE/experiments/weights/` and pass the matching `--model` name. Use a fresh `--cache` directory when regenerating crops with a different decoder.

## Protocol

- Query with the largest-area crop per tracklet. Represent each gallery tracklet by an L2-normalized, box-area-weighted average of up to 10 crop embeddings.
- Compare cosine, mean-centering, alpha query expansion (αQE), database-side augmentation (DBA) and k-reciprocal re-ranking. Preserve the reference grid and first-best tie break on S02.
- Keep the reference's full-gallery neighborhoods for post-processing. Exclude the query camera when scoring Rank-1, Recall@5 and mAP. Use queries with at least one positive in another camera.
- Compare the identical model and `C5` keys in the original `alt4_matching_S02_S05.json`. Keep S02/S05 metrics, the selected parameters and deltas in the result JSON.
