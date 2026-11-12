# Vehicle ReID Model Comparison and FAISS Benchmark

This experiment evaluates pretrained image embedding models for cross-camera vehicle re-identification and compares exact versus approximate nearest-neighbor search using FAISS.

## 1. ReID Model Comparison (9.3.3)

### Setup

- Dataset: AI City Challenge 2022 Track 1 MTMC Tracking
- Scenarios: S03 (training) and S05 (validation)
- Models: DINOv2-small, CLIP ViT-B/32, SigLIP-base
- Method: Extract ground-truth vehicle crops, generate normalized image embeddings, and rank gallery images by cosine similarity.
- Evaluation: Cross-camera Rank-1 accuracy, mean Average Precision (mAP), and CPU inference time per image.
- No model fine-tuning was performed.

For S05, the evaluation used 3,754 vehicle crops from 19 cameras, representing 336 vehicle IDs. Of these, 3,747 crops were eligible as queries with cross-camera matches.

### S05 Results

| Model | Rank-1 | mAP | Seconds/Image |
|---|---:|---:|---:|
| DINOv2-small | 12.60% | 3.13% | 0.211 |
| CLIP ViT-B/32 | 12.12% | 3.70% | 0.145 |
| SigLIP-base | 38.16% | 15.32% | 0.427 |

SigLIP achieved the highest retrieval accuracy, outperforming both DINOv2 and CLIP. CLIP had the fastest embedding extraction time.

### S03 Results

| Model | Rank-1 | mAP | Seconds/Image |
|---|---:|---:|---:|
| DINOv2-small | 21.02% | 17.98% | 0.245 |
| CLIP ViT-B/32 | 34.39% | 26.61% | 0.138 |
| SigLIP-base | 76.43% | 52.83% | 0.414 |

S03 was a smaller preliminary evaluation with 157 crops and 18 vehicle IDs. Because S03 and S05 have different gallery sizes and vehicle distributions, their scores should not be directly interpreted as a controlled comparison.

## 2. FAISS Indexing Benchmark (9.3.7)

### Setup

The benchmark compares two FAISS indexes:

- **IndexFlatIP:** Exact inner-product search.
- **IndexHNSWFlat:** Approximate nearest-neighbor search.

The benchmark uses normalized 768-dimensional SigLIP embeddings extracted from S05. Larger galleries are synthetically generated from these embeddings to evaluate search scalability.

Settings:
- Gallery sizes: 1,000, 10,000, and 100,000
- Queries: 50
- Top-K: 10
- Repeats: 3
- FAISS CPU threads: 4

### Results

| Gallery Size | FlatIP (ms/query) | HNSW (ms/query) | HNSW Recall@10 |
|---|---:|---:|---:|
| 1,000 | 0.025 | 0.026 | 100.0% |
| 10,000 | 0.975 | 0.175 | 96.0% |
| 100,000 | 4.596 | 0.149 | 95.2% |

At 1,000 embeddings, exact search was already fast enough, with no meaningful speed advantage from HNSW.

At 100,000 embeddings, HNSW was approximately 31 times faster, but required more index-building time and did not reproduce every exact top-10 neighbor.

### Limitations

- ReID evaluation uses ground-truth vehicle crops rather than detector-generated bounding boxes.
- Models are pretrained and are not fine-tuned on the vehicle dataset.
- Inference timings were measured on CPU and may differ on GPU.
- The 10k and 100k FAISS galleries are synthetic expansions, not collections of unique real vehicles.
- FAISS Recall@10 measures agreement with exact search, not vehicle identification accuracy.
- FAISS timings may vary depending on hardware, query sampling, and system load.

## 3. Reproducing the Experiments

Install dependencies from this directory:

```bash
uv sync
```

Prepare the S05 vehicle crops:

```bash
uv run python prepare_dataset.py \
  --split validation \
  --scenario S05 \
  --stride 30 \
  --max-per-track 3 \
  --output data/crops_s05
```

Run the model comparison:

```bash
uv run python compare_models.py \
  --manifest data/crops_s05/manifest.csv \
  --output results/s05
```

Run the FAISS benchmark:

```bash
uv run python benchmark_search.py \
  --embeddings results/s05/siglip_embeddings.npy \
  --sizes 1000 10000 100000 \
  --queries 50 \
  --k 10 \
  --repeats 3 \
  --threads 4 \
  --output results/s05/siglip_search_benchmark.csv
```

The AI City dataset must be downloaded separately and placed at the expected dataset location.

## 4. Conclusion

SigLIP is the strongest of the three tested pretrained models for cross-camera vehicle retrieval on S05, although it requires more inference time.

For the current dataset scale, exact FAISS search is sufficiently fast. Approximate indexing becomes more useful for substantially larger galleries, where lower query latency may justify additional indexing time and a small loss in nearest-neighbor recall.
