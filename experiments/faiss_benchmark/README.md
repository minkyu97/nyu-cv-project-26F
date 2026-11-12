# FAISS Indexing Throughput Benchmark (9.3.7)

This experiment compares exact and approximate nearest-neighbor search for cross-camera vehicle re-identification. The goal is to determine whether approximate indexing is necessary as the vehicle embedding gallery grows.

## Setup

The benchmark compares two FAISS indexes:

- **IndexFlatIP:** Exact inner-product search.
- **IndexHNSWFlat:** Approximate nearest-neighbor search using a graph-based index.

The input consists of normalized 768-dimensional SigLIP embeddings generated from the AI City Challenge 2022 Track 1 S05 scenario in the ReID model comparison experiment (9.3.3).

To test larger gallery sizes, the script synthetically expands the original 3,754 embeddings. These expanded galleries do not represent additional unique vehicles.

Settings:
- Gallery sizes: 1,000, 10,000, and 100,000
- Queries: 50
- Top-K: 10
- Repeats: 3
- FAISS CPU threads: 4

## Results

| Gallery Size | IndexFlatIP (ms/query) | IndexHNSWFlat (ms/query) | HNSW Recall@10 |
|---|---:|---:|---:|
| 1,000 | 0.025 | 0.026 | 100.0% |
| 10,000 | 0.975 | 0.175 | 96.0% |
| 100,000 | 4.596 | 0.149 | 95.2% |

At 1,000 embeddings, exact search was already fast enough that approximate indexing offered no meaningful advantage.

At 10,000 embeddings, HNSW was approximately 5.6 times faster. At 100,000 embeddings, it was approximately 31 times faster, but it did not recover every neighbor returned by exact search.

HNSW also required substantially more time to build the index. At 100,000 embeddings, FlatIP took approximately 0.095 seconds to build, compared with 22.03 seconds for HNSW.

## Reproduction

Install the dependencies:

```bash
uv sync
```

Generate the SigLIP embeddings using the ReID comparison experiment first, then run the benchmark from this directory:

```bash
uv run python benchmark_search.py \
  --embeddings ../reid_comparison/results/s05/siglip_embeddings.npy \
  --sizes 1000 10000 100000 \
  --queries 50 \
  --k 10 \
  --repeats 3 \
  --threads 4 \
  --output results/siglip_search_benchmark.csv
```

## Limitations

- The 10k and 100k galleries are synthetically generated from the original embeddings.
- Recall@10 measures agreement with exact search results, not vehicle identification accuracy.
- Search latency depends on hardware, indexing parameters, and query distribution.
- Results were measured using FAISS on CPU.

## Conclusion

Exact search is sufficient for small vehicle galleries. HNSW becomes more useful at larger scales, where faster retrieval may justify the additional index-building time and a small reduction in nearest-neighbor recall.
