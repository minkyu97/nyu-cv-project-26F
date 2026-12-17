import argparse
import platform
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


def normalize(vectors):
    """Return contiguous, L2-normalized float32 vectors."""
    vectors = np.array(
        vectors, dtype=np.float32, order="C", copy=True
    )

    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Expected a non-empty 2D embedding array")

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain invalid values")

    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Embeddings contain zero-length vectors")

    faiss.normalize_L2(vectors)
    return vectors


def load_data(embedding_path, manifest_path):
    """Load embeddings and their corresponding metadata."""
    embeddings = normalize(np.load(embedding_path))
    manifest = pd.read_csv(manifest_path, dtype=str)

    required = {"image_path", "vehicle_id", "camera_id"}

    if not required.issubset(manifest.columns):
        raise ValueError("Manifest is missing required columns")

    if len(embeddings) != len(manifest):
        raise ValueError("Embedding and manifest row counts differ")

    if manifest[list(required)].isna().any().any():
        raise ValueError("Manifest contains missing metadata")

    if manifest["image_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate image paths")

    return embeddings, manifest


def split_query_gallery(embeddings, manifest, num_queries, rng):
    """Select distinct queries and exclude them from the gallery pool."""
    if not 0 < num_queries < len(embeddings):
        raise ValueError("Invalid number of queries")

    indices = rng.permutation(len(embeddings))

    query_indices = indices[:num_queries]
    gallery_indices = indices[num_queries:]

    assert len(np.intersect1d(
        query_indices, gallery_indices
    )) == 0

    queries = embeddings[query_indices].copy()
    gallery_pool = embeddings[gallery_indices].copy()

    gallery_manifest = (
        manifest.iloc[gallery_indices]
        .reset_index(drop=True)
    )

    return queries, gallery_pool, gallery_manifest


def calibrate_noise(embeddings, manifest):
    """Estimate noise from real cross-camera positive pairs."""
    ids = manifest["vehicle_id"].to_numpy()
    cameras = manifest["camera_id"].to_numpy()

    positive_similarities = []

    for vehicle_id in np.unique(ids):
        indices = np.flatnonzero(ids == vehicle_id)

        if len(indices) < 2:
            continue

        vectors = embeddings[indices]
        similarities = vectors @ vectors.T

        vehicle_cameras = cameras[indices]

        cross_camera = (
            vehicle_cameras[:, None]
            != vehicle_cameras[None, :]
        )

        upper = np.triu(
            np.ones(similarities.shape, dtype=bool),
            k=1,
        )

        values = similarities[cross_camera & upper]

        if len(values):
            positive_similarities.append(values)

    if not positive_similarities:
        raise ValueError("No cross-camera positive pairs found")

    positives = np.concatenate(positive_similarities)
    target = float(np.median(positives))

    if not 0 < target < 1:
        raise ValueError("Invalid target cosine similarity")

    dimension = embeddings.shape[1]

    sigma = float(
        np.sqrt((1 / target**2 - 1) / dimension)
    )

    return sigma, target, len(positives)


def create_gallery(embeddings, size, rng, sigma):
    """Construct a real or synthetically expanded gallery."""
    if size < 1:
        raise ValueError("Gallery size must be positive")

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise sigma must be finite and non-negative")

    pool_size, dimension = embeddings.shape

    # Use real embeddings without replacement when possible.
    if size <= pool_size:
        indices = rng.choice(
            pool_size, size=size, replace=False
        )

        gallery = embeddings[indices].copy()

        metadata = {
            "gallery_type": "real",
            "num_real": size,
            "num_synthetic": 0,
            "noise_sigma": 0.0,
            "source_copy_cosine_mean": np.nan,
            "source_copy_cosine_median": np.nan,
        }

        return gallery, metadata

    # Preserve every real embedding and expand the gallery.
    num_synthetic = size - pool_size

    gallery = np.empty(
        (size, dimension), dtype=np.float32
    )

    gallery[:pool_size] = embeddings

    source_cosines = np.empty(
        num_synthetic, dtype=np.float32
    )

    # Generate synthetic embeddings in chunks to limit memory use.
    chunk_size = 4096

    for start in range(0, num_synthetic, chunk_size):
        end = min(start + chunk_size, num_synthetic)
        count = end - start

        source_indices = rng.integers(
            0, pool_size, size=count
        )

        sources = embeddings[source_indices]

        noise = rng.normal(
            loc=0.0,
            scale=sigma,
            size=sources.shape,
        ).astype(np.float32)

        synthetic = normalize(sources + noise)

        gallery[
            pool_size + start:pool_size + end
        ] = synthetic

        source_cosines[start:end] = np.sum(
            sources * synthetic, axis=1
        )

    metadata = {
        "gallery_type": "synthetic_expanded",
        "num_real": pool_size,
        "num_synthetic": num_synthetic,
        "noise_sigma": sigma,
        "source_copy_cosine_mean": float(
            np.mean(source_cosines)
        ),
        "source_copy_cosine_median": float(
            np.median(source_cosines)
        ),
    }

    return gallery, metadata


def build_flat(gallery):
    """Build an exact inner-product index."""
    index = faiss.IndexFlatIP(gallery.shape[1])

    start = time.perf_counter()
    index.add(gallery)
    elapsed = time.perf_counter() - start

    return index, elapsed


def build_hnsw(gallery, m, ef_construction, ef_search):
    """Build an approximate HNSW inner-product index."""
    index = faiss.IndexHNSWFlat(
        gallery.shape[1],
        m,
        faiss.METRIC_INNER_PRODUCT,
    )

    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search

    start = time.perf_counter()
    index.add(gallery)
    elapsed = time.perf_counter() - start

    return index, elapsed


def benchmark_search(index, queries, k, repeats):
    """Measure individual latency and batch throughput separately."""
    if not 0 < k <= index.ntotal:
        raise ValueError("Invalid top-k value")

    if repeats < 1 or len(queries) == 0:
        raise ValueError("Invalid benchmark configuration")

    # Warm up both individual and batch search paths.
    for i in range(min(10, len(queries))):
        index.search(queries[i:i + 1], k)

    index.search(queries, k)

    single_timings = []
    batch_timings = []

    single_indices = np.empty(
        (len(queries), k), dtype=np.int64
    )

    for repeat in range(repeats):
        for i in range(len(queries)):
            query = queries[i:i + 1]

            start = time.perf_counter()
            _, indices = index.search(query, k)
            elapsed = time.perf_counter() - start

            single_timings.append(elapsed * 1000)

            if repeat == 0:
                single_indices[i] = indices[0]

    for _ in range(repeats):
        start = time.perf_counter()
        _, batch_indices = index.search(queries, k)
        elapsed = time.perf_counter() - start

        batch_timings.append(elapsed)

    batch_seconds = float(np.median(batch_timings))

    metrics = {
        "single_query_median_ms": float(
            np.median(single_timings)
        ),
        "single_query_p95_ms": float(
            np.percentile(single_timings, 95)
        ),
        "batch_ms_per_query": (
            batch_seconds * 1000 / len(queries)
        ),
        "batch_queries_per_second": (
            len(queries) / batch_seconds
        ),
    }

    return single_indices, batch_indices, metrics


def recall_at_k(exact_indices, approx_indices):
    """Measure top-k neighbor agreement with exact search."""
    if exact_indices.shape != approx_indices.shape:
        raise ValueError("Search result shapes differ")

    recalls = []

    for exact, approx in zip(
        exact_indices, approx_indices
    ):
        exact_set = set(exact.tolist())
        approx_set = set(approx.tolist())

        exact_set.discard(-1)
        approx_set.discard(-1)

        if not exact_set:
            raise ValueError("Empty exact search result")

        recalls.append(
            len(exact_set & approx_set) / len(exact_set)
        )

    return float(np.mean(recalls))


def serialized_size_mb(index):
    """Measure serialized index size in MiB."""
    serialized = faiss.serialize_index(index)
    return serialized.nbytes / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark exact and approximate FAISS search"
    )

    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--manifest", required=True)

    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=[1000, 10000, 100000],
    )

    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--m", type=int, default=16)
    parser.add_argument(
        "--ef-construction", type=int, default=80
    )
    parser.add_argument(
        "--ef-search", type=int, default=64
    )

    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=None,
        help="Override automatic noise calibration",
    )

    parser.add_argument(
        "--output",
        default="results/search_benchmark_v2.csv",
    )

    args = parser.parse_args()

    positive_args = [
        args.queries, args.k, args.repeats,
        args.threads, args.m,
        args.ef_construction, args.ef_search,
    ]

    if any(value < 1 for value in positive_args):
        parser.error("Benchmark parameters must be positive")

    if args.ef_search < args.k:
        parser.error("ef-search must be at least k")

    if args.noise_sigma is not None:
        if (
            not np.isfinite(args.noise_sigma)
            or args.noise_sigma < 0
        ):
            parser.error("Invalid noise sigma")

    faiss.omp_set_num_threads(args.threads)

    embeddings, manifest = load_data(
        args.embeddings, args.manifest
    )

    rng = np.random.default_rng(args.seed)

    queries, pool, pool_manifest = split_query_gallery(
        embeddings, manifest, args.queries, rng
    )

    calibrated_sigma, target, num_pairs = calibrate_noise(
        pool, pool_manifest
    )

    sigma = (
        calibrated_sigma
        if args.noise_sigma is None
        else args.noise_sigma
    )

    sizes = sorted(set(args.sizes + [len(pool)]))

    if any(size < args.k for size in sizes):
        parser.error("Gallery sizes must be at least k")

    print("Embeddings:", embeddings.shape)
    print("Queries:", queries.shape)
    print("Real gallery pool:", pool.shape)
    print("Gallery sizes:", sizes)
    print("Calibrated sigma:", calibrated_sigma)
    print("Selected sigma:", sigma)
    print("Target cosine:", target)
    print("Calibration pairs:", num_pairs)
    print("FAISS threads:", args.threads)

    results = []

    for size in sizes:
        print(
            f"\nBenchmarking gallery size: {size:,}",
            flush=True,
        )

        gallery_rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, size])
        )

        gallery, gallery_metadata = create_gallery(
            pool, size, gallery_rng, sigma
        )

        common = {
            "gallery_size": size,
            "embedding_dim": embeddings.shape[1],
            "num_queries": len(queries),
            "k": args.k,
            "repeats": args.repeats,
            "threads": args.threads,
            "seed": args.seed,
            "calibrated_sigma": calibrated_sigma,
            "target_source_cosine": target,
            "calibration_pairs": num_pairs,
            "noise_mode": (
                "calibrated"
                if args.noise_sigma is None
                else "manual"
            ),
            "faiss_version": faiss.__version__,
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "embeddings_file": Path(args.embeddings).name,
            "manifest_file": Path(args.manifest).name,
            **gallery_metadata,
        }

        flat, flat_build = build_flat(gallery)

        exact_single, exact_batch, flat_metrics = (
            benchmark_search(
                flat, queries, args.k, args.repeats
            )
        )

        results.append({
            **common,
            "index": "IndexFlatIP",
            "build_seconds": flat_build,
            "index_size_mib": serialized_size_mb(flat),
            "m": None,
            "ef_construction": None,
            "ef_search": None,
            "single_recall_at_k": 1.0,
            "batch_recall_at_k": 1.0,
            **flat_metrics,
        })

        print(
            "FlatIP single-query latency: "
            f"{flat_metrics['single_query_median_ms']:.4f} ms",
            flush=True,
        )

        del flat

        hnsw, hnsw_build = build_hnsw(
            gallery,
            args.m,
            args.ef_construction,
            args.ef_search,
        )

        approx_single, approx_batch, hnsw_metrics = (
            benchmark_search(
                hnsw, queries, args.k, args.repeats
            )
        )

        single_recall = recall_at_k(
            exact_single, approx_single
        )

        batch_recall = recall_at_k(
            exact_batch, approx_batch
        )

        results.append({
            **common,
            "index": "IndexHNSWFlat",
            "build_seconds": hnsw_build,
            "index_size_mib": serialized_size_mb(hnsw),
            "m": args.m,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
            "single_recall_at_k": single_recall,
            "batch_recall_at_k": batch_recall,
            **hnsw_metrics,
        })

        print(
            "HNSW single-query latency: "
            f"{hnsw_metrics['single_query_median_ms']:.4f} ms",
            flush=True,
        )

        print(
            f"HNSW Recall@{args.k}: "
            f"{single_recall:.4f}",
            flush=True,
        )

        print(
            "Exact single/batch agreement: "
            f"{recall_at_k(exact_single, exact_batch):.4f}",
            flush=True,
        )

        del hnsw, gallery

        # Save completed results after each gallery size.
        output_path = Path(args.output)
        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        pd.DataFrame(results).to_csv(
            output_path, index=False
        )

    df = pd.DataFrame(results)

    display_columns = [
        "gallery_size",
        "gallery_type",
        "index",
        "build_seconds",
        "single_query_median_ms",
        "single_query_p95_ms",
        "batch_ms_per_query",
        "batch_queries_per_second",
        "single_recall_at_k",
        "batch_recall_at_k",
        "index_size_mib",
    ]

    print("\nFinal results:")
    print(df[display_columns].to_string(index=False))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
