
import argparse
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


def normalize(vectors):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def create_gallery(embeddings, size, rng):
    """Expand real embeddings with noisy synthetic variations."""
    indices = rng.integers(0, len(embeddings), size=size)
    gallery = embeddings[indices].copy()

    noise = rng.normal(
        loc=0.0,
        scale=0.05,
        size=gallery.shape,
    ).astype(np.float32)

    gallery += noise
    return normalize(gallery)


def build_flat(gallery):
    index = faiss.IndexFlatIP(gallery.shape[1])

    start = time.perf_counter()
    index.add(gallery)
    elapsed = time.perf_counter() - start

    return index, elapsed


def build_hnsw(gallery, m=16, ef_construction=80):
    index = faiss.IndexHNSWFlat(
        gallery.shape[1],
        m,
        faiss.METRIC_INNER_PRODUCT,
    )
    index.hnsw.efConstruction = ef_construction

    start = time.perf_counter()
    index.add(gallery)
    elapsed = time.perf_counter() - start

    return index, elapsed


def benchmark_search(index, queries, k, repeats):
    # Warm-up before measuring.
    index.search(queries[:1], k)

    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        _, indices = index.search(queries, k)
        elapsed = time.perf_counter() - start

        timings.append(
            elapsed * 1000 / len(queries)
        )

    return indices, float(np.median(timings))


def recall_at_k(exact_indices, approx_indices):
    recalls = []

    for exact, approx in zip(exact_indices, approx_indices):
        exact_set = set(exact.tolist())
        approx_set = set(approx.tolist())

        recalls.append(
            len(exact_set & approx_set) / len(exact_set)
        )

    return float(np.mean(recalls))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--embeddings",
        default="results/clip_embeddings.npy",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[1000, 10000, 100000],
    )
    parser.add_argument(
        "--queries", type=int, default=50
    )
    parser.add_argument(
        "--k", type=int, default=10
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )
    parser.add_argument(
        "--threads", type=int, default=4
    )
    parser.add_argument(
        "--output",
        default="results/search_benchmark.csv",
    )

    args = parser.parse_args()

    if args.queries < 1 or args.k < 1 or args.repeats < 1:
        parser.error("queries, k, and repeats must be positive")

    faiss.omp_set_num_threads(args.threads)

    embeddings = np.load(args.embeddings)
    embeddings = normalize(embeddings)

    print(f"Embeddings: {embeddings.shape}")
    print(f"FAISS threads: {args.threads}")

    rng = np.random.default_rng(42)
    results = []

    for size in args.sizes:
        if size < args.k:
            raise ValueError("Gallery size must be >= k")

        print(f"\nBenchmarking gallery size: {size:,}", flush=True)

        gallery = create_gallery(embeddings, size, rng)

        # Use real embeddings as independent search queries.
        query_indices = rng.integers(
            0, len(embeddings), size=args.queries
        )
        queries = embeddings[query_indices].copy()

        flat, flat_build = build_flat(gallery)

        exact_indices, flat_latency = benchmark_search(
            flat, queries, args.k, args.repeats
        )

        results.append({
            "gallery_size": size,
            "index": "IndexFlatIP",
            "build_seconds": flat_build,
            "latency_ms_per_query": flat_latency,
            "recall_at_10": 1.0,
        })

        print(
            f"Flat: {flat_latency:.3f} ms/query",
            flush=True,
        )

        hnsw, hnsw_build = build_hnsw(gallery)
        hnsw.hnsw.efSearch = 64

        approx_indices, hnsw_latency = benchmark_search(
            hnsw, queries, args.k, args.repeats
        )

        recall = recall_at_k(
            exact_indices, approx_indices
        )

        results.append({
            "gallery_size": size,
            "index": "IndexHNSWFlat",
            "build_seconds": hnsw_build,
            "latency_ms_per_query": hnsw_latency,
            "recall_at_10": recall,
        })

        print(
            f"HNSW: {hnsw_latency:.3f} ms/query",
            flush=True,
        )
        print(f"Recall@10: {recall:.3f}", flush=True)

        del flat, hnsw, gallery

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    print("\nFinal results:")
    print(df.to_string(index=False))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
