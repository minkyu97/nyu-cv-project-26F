
# Vehicle ReID Model Comparison and Search Benchmark

This experiment compares three pretrained image embedding models for cross-camera vehicle re-identification (ReID) and evaluates the performance of exact and approximate nearest-neighbor search using FAISS.

## 1. ReID Model Comparison (9.3.3)

### Setup

- **Dataset:** AI City Challenge 2022 Track 1 MTMC Tracking
- **Scenarios:** S03 (training) and S05 (validation)
- **Models:** DINOv2-small, CLIP ViT-B/32, and SigLIP-base
- **Method:** Extract ground-truth vehicle crops, generate L2-normalized image embeddings, and rank gallery images using cosine similarity.
- **Evaluation metrics:** Cross-camera Rank-1 accuracy, mean Average Precision (mAP), and inference time per image.
- **Hardware:** CPU for the initial experiments and NVIDIA GeForce RTX 2080 Ti for GPU benchmarking.
- **Training:** All models were evaluated using pretrained checkpoints without additional fine-tuning.

The evaluation uses cross-camera retrieval, where each query is matched against images from other cameras. Images without eligible cross-camera matches are excluded from the query set.

Two scenarios were evaluated:

- **S03:** 157 vehicle crops from 18 vehicle IDs across 6 cameras, with 157 valid queries.
- **S05:** 3,754 vehicle crops from 336 vehicle IDs across 19 cameras, with 3,747 valid queries.

### S05 Results

| Model | Rank-1 | mAP | CPU (ms/image) | GPU (ms/image) | Speedup |
|---|---:|---:|---:|---:|---:|
| DINOv2-small | 12.60% | 3.13% | 211 | 12.48 | 16.9x |
| CLIP ViT-B/32 | 12.12% | 3.70% | 145 | 8.30 | 17.5x |
| **SigLIP-base** | **38.16%** | **15.32%** | 427 | 9.63 | **44.3x** |

SigLIP achieved the highest Rank-1 accuracy and mAP on S05, with a considerable improvement over DINOv2 and CLIP. Although CLIP had the shortest GPU inference time, SigLIP was only slightly slower while providing substantially better retrieval accuracy.

GPU acceleration also reduced SigLIP's inference time from approximately 427 ms to 9.63 ms per image, corresponding to a 44.3x speedup.

### S03 Results

| Model | Rank-1 | mAP | CPU (ms/image) | GPU (ms/image) | Speedup |
|---|---:|---:|---:|---:|---:|
| DINOv2-small | 21.02% | 17.98% | 245 | 14.39 | 17.0x |
| CLIP ViT-B/32 | 34.39% | 26.61% | 138 | 8.79 | 15.7x |
| **SigLIP-base** | **76.43%** | **52.83%** | 414 | 9.34 | **44.3x** |

SigLIP also performed best on S03, reaching 76.43% Rank-1 accuracy and 52.83% mAP. The results were higher than those on S05 for all three models.

However, S03 contains fewer vehicles and a smaller gallery than S05. Differences in gallery size and vehicle distribution affect retrieval difficulty, so the two scenarios should not be treated as a controlled comparison.

### CPU and GPU Comparison

GPU inference was evaluated on an NVIDIA GeForce RTX 2080 Ti using CUDA. The same pretrained checkpoints and evaluation procedure were used for both CPU and GPU experiments.

CUDA synchronization was added before and after the timed inference operations to obtain more reliable GPU measurements. The reported inference times include model forward computation and embedding normalization, but exclude image loading, preprocessing, and transfers back to CPU.

All three models produced the same Rank-1 and mAP scores on CPU and GPU. The main difference was inference speed.

Across both scenarios, GPU acceleration reduced inference time by approximately 16–18x for DINOv2 and CLIP, and 44x for SigLIP. These measurements were collected from individual runs and may vary depending on hardware and system load.

## 2. FAISS Indexing Benchmark (9.3.7)

### Setup

The benchmark compares two FAISS indexes:

- **IndexFlatIP:** Exact inner-product search.
- **IndexHNSWFlat:** Approximate nearest-neighbor search using a hierarchical navigable small-world graph.

The benchmark uses normalized 768-dimensional SigLIP embeddings extracted from S05. Larger galleries were synthetically generated from these embeddings to evaluate search scalability.

Settings:

- **Gallery sizes:** 1,000, 10,000, and 100,000
- **Queries:** 50
- **Top-K:** 10
- **Repeats:** 3
- **FAISS CPU threads:** 4

### Results

| Gallery Size | FlatIP (ms/query) | HNSW (ms/query) | HNSW Recall@10 |
|---|---:|---:|---:|
| 1,000 | 0.025 | 0.026 | 100.0% |
| 10,000 | 0.975 | 0.175 | 96.0% |
| 100,000 | 4.596 | 0.149 | 95.2% |

For a gallery of 1,000 embeddings, both indexes had similar query times, with no meaningful advantage from approximate search.

At 10,000 embeddings, HNSW reduced query latency from 0.975 ms to 0.175 ms.

At 100,000 embeddings, HNSW was approximately 31x faster than FlatIP, reducing query time from 4.596 ms to 0.149 ms. However, HNSW required additional index-building time and did not always return the same top-10 neighbors as exact search.

These results suggest that exact search is suitable for smaller galleries, while approximate indexing becomes more useful as the number of embeddings increases.

### Limitations

- ReID evaluation uses ground-truth vehicle crops rather than bounding boxes generated by a vehicle detector.
- All three models use pretrained weights without fine-tuning on the AI City dataset.
- CPU and GPU inference times exclude image loading, preprocessing, and embedding transfers to CPU.
- GPU inference timings were measured on a shared GPU and may vary with system load.
- The 10,000 and 100,000 embedding FAISS galleries are synthetic expansions rather than collections of unique real vehicles.
- FAISS Recall@10 measures agreement with exact nearest-neighbor search, not vehicle identification accuracy.
- FAISS benchmark results may vary with hardware, query sampling, and system configuration.

## 3. Reproducing the Experiments

Install dependencies from the `experiments/reid_comparison` directory:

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

The GPU results were generated on the NYU CIMS CUDA2 server using a modified copy of `compare_models.py` with CUDA enabled and synchronization added for inference timing. The local script currently runs on CPU by default.

### Results Directory

CPU results are stored in:

- `results/s03/`
- `results/s05/`

GPU results are stored in:

- `results/gpu_sync/s03/`
- `results/gpu_sync/s05/`

Each GPU results directory contains:

- `model_comparison.csv`
- `dinov2_embeddings.npy`
- `clip_embeddings.npy`
- `siglip_embeddings.npy`

## 4. Conclusion

Among the three pretrained models evaluated, SigLIP consistently achieved the highest cross-camera retrieval accuracy on both S03 and S05. On the larger S05 scenario, SigLIP reached 38.16% Rank-1 accuracy and 15.32% mAP, outperforming DINOv2 and CLIP.

GPU acceleration reduced SigLIP's inference time to approximately 9.63 ms per image on S05. Although CLIP remained slightly faster, SigLIP provided a substantially better balance of retrieval accuracy and inference speed. Based on these results, SigLIP is the preferred embedding model for the current vehicle ReID pipeline.

The FAISS benchmark also showed that exact nearest-neighbor search is sufficient for the current gallery size. HNSW offers greater speed improvements for larger galleries, although approximate search introduces a small loss in nearest-neighbor recall.

Further evaluation with detector-generated crops and additional vehicle datasets would help determine how well these results generalize to a complete multi-camera tracking pipeline.
