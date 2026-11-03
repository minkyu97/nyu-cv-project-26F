"""Alt C7: does the search index need FAISS? numpy brute force vs FAISS Flat / IVF / HNSW (CPU).

Galleries: the real S05 detected-tracklet gallery (2,640 x CLIP-ReID embeddings) and synthetic city-scale galleries
of 100k and 1M items built by jittering real SigLIP2-ReID crop embeddings (13k x 512, sigma 0.01 per dim, i.e. cosine
~0.97 to the source) so that they keep the cluster structure of real Re-ID features (i.i.d. random vectors would be an
unrealistic worst case for ANN indexes). Measures build time, per-query latency (batch of 100 queries) and recall@10
against exact search.
"""
import json
import os
import time

import faiss
import numpy as np

from common import ROOT, save_json

rng = np.random.default_rng(0)


def l2n(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def bench(G, Q, name):
    out = {}
    exact = np.argsort(-(Q @ G.T), 1)[:, :10]  # ground truth (not timed)
    t = time.time()  # what a real numpy search would do: one matmul + partial selection of the top 10
    S = Q @ G.T
    top = np.argpartition(-S, 10, axis=1)[:, :10]
    np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1)
    out["numpy brute force"] = dict(build_s=0.0, ms_per_query=(time.time() - t) / len(Q) * 1e3, recall10=1.0,
                                    mem_mb=G.nbytes / 1e6)
    d = G.shape[1]
    nlist = max(16, int(4 * np.sqrt(len(G))))
    cands = {"FAISS Flat": lambda: faiss.IndexFlatIP(d),
             "FAISS IVF-Flat": lambda: faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT),
             "FAISS HNSW32": lambda: faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)}
    for k, make in cands.items():
        if k == "FAISS IVF-Flat" and len(G) < 39 * nlist:
            continue  # too few points to train the coarse quantizer
        idx = make()
        t = time.time()
        if not idx.is_trained:
            idx.train(G)
        idx.add(G)
        build = time.time() - t
        if k == "FAISS IVF-Flat":
            idx.nprobe = 16
        if k == "FAISS HNSW32":
            idx.hnsw.efSearch = 64
        t = time.time()
        _, I = idx.search(Q, 10)
        lat = (time.time() - t) / len(Q) * 1e3
        rec = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, exact)]))
        out[k] = dict(build_s=build, ms_per_query=lat, recall10=rec)
    for k, v in out.items():
        print(f"{name:28} {k:18} build {v['build_s']:6.2f}s  {v['ms_per_query']:7.3f} ms/query  recall@10 {v['recall10']:.3f}", flush=True)
    return out


res = {}
E = np.load(os.path.join(ROOT, "cache", "crops_pred", "emb", "clipreid_pt_c05_S05.npy"))
idx = json.load(open(os.path.join(ROOT, "cache", "crops_pred", "index_S05.json")))
groups = {}
for i, r in enumerate(idx):
    groups.setdefault((r["cam"], r["tid"]), []).append(i)
G = l2n(np.stack([E[v].mean(0) for v in groups.values()]))
res["real S05 tracklets (2.6k x 1280)"] = bench(G, l2n(E[rng.choice(len(E), 100, replace=False)]), f"real {len(G)} x {G.shape[1]}")
base = np.load(os.path.join(ROOT, "cache", "crops_pred", "emb", "siglip2_reid_S05.npy")).astype(np.float32)
for n in (100_000, 1_000_000):
    G = np.empty((n, base.shape[1]), np.float32)
    for i in range(0, n, 100_000):  # chunked to keep peak memory low
        k = min(100_000, n - i)
        G[i:i + k] = l2n(base[rng.integers(0, len(base), k)] + 0.01 * rng.standard_normal((k, base.shape[1]), dtype=np.float32))
    Q = l2n(base[rng.choice(len(base), 100, replace=False)] + 0.01 * rng.standard_normal((100, base.shape[1]), dtype=np.float32))
    res[f"synthetic {n} x 512 (jittered real)"] = bench(G, Q, f"synthetic {n} x 512")
    del G
save_json(res, "alt6_index_bench.json")
