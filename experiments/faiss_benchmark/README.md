# FAISS Indexing Throughput Benchmark (9.3.7)

This experiment compares exact and approximate nearest-neighbor search for cross-camera vehicle re-identification. The goal is to determine whether approximate indexing provides enough performance improvement to justify its additional construction overhead and potential retrieval errors.

## Indexes

- **IndexFlatIP:** Exact inner-product search.
- **IndexHNSWFlat:** Approximate graph-based nearest-neighbor search.

All embeddings are L2-normalized, so inner-product similarity is equivalent to cosine similarity.

## Dataset and Embeddings

The main experiments use pretrained and fine-tuned SigLIP embeddings from the revised ReID model comparison experiment (9.3.3). Both embedding sets use the same S05 validation crops and standardized image preprocessing.

- Total embeddings: 3,754
- Embedding dimension: 768
- Vehicle identities: 336
- Cameras: 19
- Query embeddings: 500
- Remaining real gallery embeddings: 3,254

Queries are sampled without replacement and excluded from the gallery pool before synthetic gallery generation. The same random seed and manifest ordering are used for both pretrained and fine-tuned embeddings.

Query and gallery images are disjoint, although vehicle identities may overlap.

## Experimental Settings

| Parameter | Value |
|---|---|
| Gallery sizes | 1,000, 3,254, 10,000, 100,000 |
| Number of queries | 500 |
| Top-K | 10 |
| Repetitions | 3 |
| FAISS CPU threads | 4 |
| Random seed | 42 |
| HNSW M | 16 |
| HNSW efConstruction | 80 |
| Default HNSW efSearch | 64 |
| Additional efSearch values | 128, 256 |

The 1,000-vector gallery is sampled without replacement from the real gallery pool. The 3,254-vector gallery contains all remaining real embeddings.

Larger galleries retain all 3,254 real embeddings and add synthetic vectors sampled from the gallery pool with Gaussian noise, followed by L2 normalization.

## Synthetic Gallery Calibration

The benchmark estimates the median cosine similarity between same-vehicle, cross-camera embedding pairs in the gallery pool.

The Gaussian noise standard deviation is estimated as:

    sigma = sqrt((1 / target_cosine^2 - 1) / dimension)

This approximation targets the observed within-identity cosine similarity. Calibration uses 18,078 cross-camera positive pairs for the revised S05 gallery pool.

| Embeddings | Calibrated sigma | Target cosine | Measured median cosine (100K) |
|---|---:|---:|---:|
| Pretrained SigLIP | 0.029592 | 0.773238 | 0.773571 |
| Fine-tuned SigLIP | 0.035257 | 0.715260 | 0.715504 |

A fixed-noise experiment with sigma = 0.012 is also included to evaluate sensitivity to more tightly clustered synthetic embeddings. The measured median source-copy cosine similarity is approximately 0.949 for both models.

Matching source-copy cosine similarity does not reproduce the full distribution of real vehicle embeddings.

## Evaluation Metrics

- **Median single-query latency:** Median search time with one query at a time.
- **P95 single-query latency:** 95th percentile of individual search latency.
- **Batch latency per query:** Median batch search time divided by the number of queries.
- **Batch throughput:** Queries processed per second.
- **Recall@K:** Average overlap between approximate and exact top-K neighbors.
- **Build time:** Time required to add gallery vectors to an initialized index.
- **Index size:** Serialized index size in MiB.

Searches are warmed up before timing. Individual and batch search latency are measured separately because FAISS can use different computational strategies for individual and batched searches.

Recall@K measures agreement with exact vector search, not vehicle identification accuracy.

## Results

### Revised Pretrained SigLIP

Calibrated synthetic noise, efSearch = 64.

| Gallery size | Type | FlatIP (ms) | HNSW (ms) | Speedup | HNSW Recall@10 |
|---:|---|---:|---:|---:|---:|
| 1,000 | Real | 0.0876 | 0.0531 | 1.65x | 100.00% |
| 3,254 | Real | 0.2884 | 0.0710 | 4.06x | 99.90% |
| 10,000 | Synthetic expanded | 0.7840 | 0.1001 | 7.83x | 99.84% |
| 100,000 | Synthetic expanded | 6.8806 | 0.2569 | 26.79x | 99.50% |

Latency values are median individual query times.

### Fine-tuned SigLIP

Calibrated synthetic noise, efSearch = 64.

| Gallery size | Type | FlatIP (ms) | HNSW (ms) | Speedup | HNSW Recall@10 |
|---:|---|---:|---:|---:|---:|
| 1,000 | Real | 0.0873 | 0.0392 | 2.23x | 100.00% |
| 3,254 | Real | 0.2787 | 0.0471 | 5.92x | 99.98% |
| 10,000 | Synthetic expanded | 0.6624 | 0.0956 | 6.93x | 99.98% |
| 100,000 | Synthetic expanded | 6.4653 | 0.2828 | 22.86x | 99.48% |

Fine-tuning preserves high approximate search recall under the calibrated-noise conditions tested.

For the full real gallery, HNSW is approximately 5.92 times faster than FlatIP, but the absolute reduction is only 0.232 ms per query.

### Construction Time and Storage

Fine-tuned SigLIP, calibrated-noise experiment.

| Gallery size | FlatIP build (s) | HNSW build (s) | FlatIP size (MiB) | HNSW size (MiB) |
|---:|---:|---:|---:|---:|
| 1,000 | 0.0017 | 0.0539 | 2.93 | 3.07 |
| 3,254 | 0.0007 | 0.1985 | 9.53 | 9.98 |
| 10,000 | 0.0149 | 0.3221 | 29.30 | 30.67 |
| 100,000 | 0.2000 | 10.6612 | 292.97 | 306.73 |

HNSW requires additional construction time and approximately 4.7% more serialized storage.

### Batch Throughput

Fine-tuned SigLIP, calibrated-noise experiment.

| Gallery size | FlatIP queries/s | HNSW queries/s |
|---:|---:|---:|
| 1,000 | 64,558 | 114,111 |
| 3,254 | 25,436 | 97,788 |
| 10,000 | 7,802 | 33,419 |
| 100,000 | 823 | 7,787 |

Batch throughput varied across executions. For the full real gallery, FlatIP throughput ranged from approximately 12,229 to 25,436 queries/s across the runs conducted. These measurements should not be interpreted as guaranteed deployment throughput.

### Timing Stability

Repeated measurements on the full real gallery using fine-tuned SigLIP and efSearch = 64:

| Metric | First run | Second run |
|---|---:|---:|
| FlatIP median latency (ms) | 0.2787 | 0.2808 |
| HNSW median latency (ms) | 0.0471 | 0.0453 |
| FlatIP P95 latency (ms) | 0.2882 | 0.2916 |
| HNSW P95 latency (ms) | 0.0603 | 0.0528 |
| HNSW Recall@10 | 99.98% | 99.98% |

Individual query latency remained relatively consistent across these two executions.

### Noise Sensitivity

HNSW Recall@10 with efSearch = 64.

| Model | Gallery size | Calibrated noise | Fixed noise (0.012) |
|---|---:|---:|---:|
| Pretrained | 10,000 | 99.84% | 99.86% |
| Pretrained | 100,000 | 99.50% | 78.50% |
| Fine-tuned | 10,000 | 99.98% | 99.78% |
| Fine-tuned | 100,000 | 99.48% | 92.92% |

At 100,000 vectors, approximate search recall is sensitive to synthetic gallery generation. Fine-tuned embeddings retain higher recall than pretrained embeddings under the fixed-noise condition tested.

### HNSW Parameter Sweep

Fine-tuned SigLIP, 100,000 vectors, fixed sigma = 0.012.

| efSearch | Median latency (ms) | P95 latency (ms) | Recall@10 | Speedup vs. FlatIP |
|---:|---:|---:|---:|---:|
| 64 | 0.1109 | 0.1994 | 92.92% | 58.23x |
| 128 | 0.1642 | 0.2299 | 97.02% | 38.37x |
| 256 | 0.2971 | 0.3691 | 98.24% | 21.10x |

Increasing efSearch improves recall at the cost of additional search latency in these experiments.

Each execution rebuilds the HNSW graph, so multithreaded construction variability may also contribute to differences.

## Recommendation

For the current vehicle ReID dataset, exact FlatIP search is recommended.

The full real benchmark gallery contains 3,254 vectors, and exact search takes approximately 0.28 ms per query with the fine-tuned SigLIP embeddings.

Although HNSW is faster, its absolute latency reduction is small at this scale. FlatIP also guarantees exact nearest neighbors and avoids graph construction overhead.

HNSW becomes more attractive for larger galleries or high-volume retrieval workloads. However, the appropriate configuration depends on the required recall, latency, and gallery distribution.

The 100,000-vector experiments demonstrate potential scaling benefits, but the sensitivity to synthetic noise means that these results should be validated on a genuinely large vehicle gallery before deployment.

## Hardware and Software

| Component | Configuration |
|---|---|
| CPU | Apple M1 |
| Memory | 8 GiB |
| Architecture | ARM64 |
| OS | macOS 26.6.2 |
| Python | 3.11.5 |
| FAISS | 1.16.0 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |
| FAISS threads | 4 |

All indexing and search measurements were conducted on CPU.

## Reproduction

Install dependencies from this directory:

```bash
uv sync --locked
```

Generate the revised pretrained and fine-tuned SigLIP embeddings using the ReID model comparison experiment in PR #4.

The revised ReID implementation is required to reproduce the main benchmark results. Embeddings and crop manifests are generated locally and are not committed to Git.

Set the path to the ReID experiment directory:

```bash
REID="../reid_comparison"
```

If using separate Git worktrees, set REID to the absolute path of the ReID experiment instead.

### Pretrained Benchmark

```bash
uv run python benchmark_search.py \
  --embeddings "$REID/results/pretrained_v2/s05/siglip_embeddings.npy" \
  --manifest "$REID/data/crops_s05_v2/manifest.csv" \
  --sizes 1000 10000 100000 \
  --queries 500 \
  --k 10 \
  --repeats 3 \
  --threads 4 \
  --seed 42 \
  --m 16 \
  --ef-construction 80 \
  --ef-search 64 \
  --output results/pretrained_v2/search_benchmark.csv
```

### Fine-tuned Benchmark

```bash
uv run python benchmark_search.py \
  --embeddings "$REID/results/finetuned_v2/siglip/s05_embeddings.npy" \
  --manifest "$REID/data/crops_s05_v2/manifest.csv" \
  --sizes 1000 10000 100000 \
  --queries 500 \
  --k 10 \
  --repeats 3 \
  --threads 4 \
  --seed 42 \
  --m 16 \
  --ef-construction 80 \
  --ef-search 64 \
  --output results/finetuned_v2/search_benchmark.csv
```

### Fixed-Noise Sensitivity

```bash
for version in pretrained_v2 finetuned_v2; do
    if [ "$version" = "pretrained_v2" ]; then
        EMBEDDINGS="$REID/results/pretrained_v2/s05/siglip_embeddings.npy"
    else
        EMBEDDINGS="$REID/results/finetuned_v2/siglip/s05_embeddings.npy"
    fi

    uv run python benchmark_search.py \
        --embeddings "$EMBEDDINGS" \
        --manifest "$REID/data/crops_s05_v2/manifest.csv" \
        --sizes 10000 100000 \
        --queries 500 \
        --k 10 \
        --repeats 3 \
        --threads 4 \
        --seed 42 \
        --m 16 \
        --ef-construction 80 \
        --ef-search 64 \
        --noise-sigma 0.012 \
        --output "results/$version/search_benchmark_sigma0012.csv"
done
```

### HNSW Parameter Sweep

```bash
for ef in 128 256; do
    uv run python benchmark_search.py \
        --embeddings "$REID/results/finetuned_v2/siglip/s05_embeddings.npy" \
        --manifest "$REID/data/crops_s05_v2/manifest.csv" \
        --sizes 100000 \
        --queries 500 \
        --k 10 \
        --repeats 3 \
        --threads 4 \
        --seed 42 \
        --m 16 \
        --ef-construction 80 \
        --ef-search "$ef" \
        --noise-sigma 0.012 \
        --output "results/finetuned_v2/search_benchmark_sigma0012_ef${ef}.csv"
done
```

The full real gallery size is automatically included in each experiment.

## Result Files

- `results/pretrained_v2/`: Revised pretrained benchmark and fixed-noise sensitivity results.
- `results/finetuned_v2/`: Fine-tuned benchmark, fixed-noise sensitivity results, and efSearch parameter sweep.
- `results/pretrained_original/`: Supplementary benchmark using the original pretrained embeddings and crop manifest with the corrected indexing methodology.

The revised pretrained and fine-tuned results are the primary results for this experiment.

## Limitations

- The 10,000 and 100,000-vector galleries are synthetically expanded and do not represent additional unique vehicles.
- Noise calibration matches a source-copy similarity statistic, not the complete embedding distribution.
- Queries are disjoint from gallery source images but not necessarily from gallery vehicle identities.
- Experiments use one query/gallery split and random seed.
- HNSW graph construction may vary with multithreading.
- Batch throughput and build time are sensitive to system load.
- Index-level recall is not vehicle ReID accuracy.
- Measurements exclude image preprocessing, embedding extraction, network communication, and other pipeline costs.
- CPU benchmark results may not generalize to the final deployment hardware.
- CPU benchmark results may not generalize to the final deployment hardware.
