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
- HNSW M: 16
- HNSW efConstruction: 80
- HNSW efSearch: 64
- Synthetic gallery noise standard deviation: 0.05
- Random seed: 42

## Results

| Gallery Size | IndexFlatIP (ms/query) | IndexHNSWFlat (ms/query) | HNSW Recall@10 |
|---|---:|---:|---:|
| 1,000 | 0.026 | 0.019 | 100.0% |
| 10,000 | 0.314 | 0.066 | 96.0% |
| 100,000 | 4.093 | 0.182 | 95.2% |

At 1,000 embeddings, both indexes completed searches in under 0.03 ms per query, so the difference was small.

At 10,000 embeddings, HNSW was approximately 4.8 times faster than FlatIP. At 100,000 embeddings, HNSW was approximately 22.5 times faster, with 95.2% Recall@10 compared with exact search.

HNSW took longer to build than FlatIP. At 100,000 embeddings, FlatIP construction took approximately 0.107 seconds, compared with 31.61 seconds for HNSW.

These results show that HNSW can reduce search time for larger galleries, although it requires more time to build and may miss some of the neighbors returned by exact search.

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
  --output results/s05/search_benchmark_verified.csv
```

## Limitations

- The 10k and 100k galleries are synthetically generated from the original embeddings.
- Recall@10 measures agreement with exact search results, not vehicle identification accuracy.
- Search latency depends on hardware, indexing parameters, and query distribution.
- Results were measured using FAISS on CPU.

## Conclusion

Exact search is sufficient for small vehicle galleries. HNSW becomes more useful at larger scales, where faster retrieval may justify the additional index-building time and a small reduction in nearest-neighbor recall.
