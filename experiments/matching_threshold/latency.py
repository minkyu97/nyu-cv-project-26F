"""CPU time per query of every matching method and grid setting on a gallery of the S05 size. CPU only, one thread.

Gallery: the sighting embeddings and cameras of the S05 index (no GT labels are read and no accuracy is computed). Queries:
200 sighting embeddings of the same index drawn with numpy default_rng(0); like the GT query crops of the evaluation, each
has a near-duplicate in the gallery (its own sighting). Per setting: the offline part (prepare) once, 10 warm-up queries,
then the CPU time (time.process_time_ns) of each of the 200 queries; the median and the 90th percentile are recorded. The
time per query covers the query part of the method only (scores of all sightings); the ranking and the hit records are the
same for every method and are not included.

  uv run python latency.py --index <S05 index dir>        # -> results/latency.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # before numpy is imported

import argparse  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402
import matching  # noqa: E402
from vehicle_search.index import load_index  # noqa: E402

N_QUERIES, N_WARMUP = 200, 10


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="S05 index directory (embeddings and cameras only)")
    args = ap.parse_args()
    idx = load_index(args.index)
    G = idx.embeddings
    cams = np.array([s["camera"] for s in idx.sightings])
    rows = np.random.default_rng(0).choice(len(G), N_QUERIES + N_WARMUP, replace=False)
    Q = G[rows]
    out = dict(gallery=dict(index=os.path.basename(os.path.abspath(args.index)), sightings=int(len(G)), dim=int(G.shape[1]),
                            cameras=int(len(set(cams)))),
               queries=N_QUERIES, warmup=N_WARMUP, threads=1, clock="time.process_time_ns",
               machine=dict(processor=platform.processor() or platform.machine(), cpus=os.cpu_count(), python=platform.python_version(),
                            numpy=np.__version__), methods={})
    for m, (_, _, grid, _) in matching.METHODS.items():
        settings = []
        for p in grid:
            t0 = time.process_time()
            st = matching.prepare(m, G, cams, p)
            prep = time.process_time() - t0
            for q in Q[:N_WARMUP]:
                matching.score(m, q, st)
            cpu, wall = [], []
            for q in Q[N_WARMUP:]:
                w0, c0 = time.perf_counter_ns(), time.process_time_ns()
                matching.score(m, q, st)
                cpu.append((time.process_time_ns() - c0) / 1e6)
                wall.append((time.perf_counter_ns() - w0) / 1e6)
            settings.append(dict(params=p, prepare_cpu_s=round(prep, 3), cpu_ms_median=float(np.median(cpu)),
                                 cpu_ms_p90=float(np.percentile(cpu, 90)), wall_ms_median=float(np.median(wall))))
        out["methods"][m] = dict(settings=settings)
        worst = max(settings, key=lambda s: s["cpu_ms_median"])
        print(f"{m}: {len(grid)} settings; per query {min(s['cpu_ms_median'] for s in settings):.3f}-{worst['cpu_ms_median']:.3f} ms, "
              f"offline up to {max(s['prepare_cpu_s'] for s in settings):.2f} s", flush=True)
    print("saved", common.save_json(out, "latency.json"))


if __name__ == "__main__":
    main()
