"""Compare the C5 matching methods on the same CityFlow tracklet embeddings."""

from collections import defaultdict

import numpy as np

SPLITS = ("S02", "S05")
TRAIN_SPLITS = ("S01", "S03", "S04")
GRIDS = {
    "none": [dict()],
    "centering": [dict()],
    "alphaQE": [dict(k=k, alpha=a) for k in (3, 5, 10) for a in (1, 3)],
    "DBA": [dict(k=k, alpha=a) for k in (2, 3, 5) for a in (1, 3)],
    "k-reciprocal": [dict(k1=k1, k2=k2, lam=l) for k1 in (10, 20) for k2 in (3, 6) for l in (0.3, 0.6)],
}


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def qe(Q, G, k, alpha):
    """Update each query with its closest gallery embeddings."""
    S = Q @ G.T
    top = np.argsort(-S, 1)[:, :k]
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return l2n(Q + (G[top] * w[..., None]).sum(1))


def dba(G, k, alpha):
    """Update each gallery embedding with its closest gallery neighbors."""
    S = G @ G.T
    top = np.argsort(-S, 1)[:, : k + 1]  # includes itself
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return l2n((G[top] * w[..., None]).sum(1))


def k_reciprocal(Q, G, k1, k2, lam):
    """Standard k-reciprocal re-ranking (Zhong et al. 2017) -> distance matrix (nq, ng)."""
    feats = np.concatenate([Q, G])
    nq, n = len(Q), len(feats)
    dist = np.clip(2 - 2 * feats @ feats.T, 0, None)
    scale = dist.max(0, keepdims=True)
    np.divide(dist, scale, out=dist, where=scale > 0)
    rank = np.argsort(dist, 1)
    V = np.zeros((n, n), np.float32)
    for i in range(n):
        fwd = rank[i, : k1 + 1]
        recip = fwd[np.any(rank[fwd, : k1 + 1] == i, 1)]
        if not len(recip):
            recip = np.array([i])
        exp = recip
        for j in recip:
            cand = rank[j, : int(np.around(k1 / 2)) + 1]
            cand_recip = cand[np.any(rank[cand, : int(np.around(k1 / 2)) + 1] == j, 1)]
            if len(np.intersect1d(cand_recip, recip)) > 2 / 3 * len(cand_recip):
                exp = np.append(exp, cand_recip)
        exp = np.unique(exp)
        w = np.exp(-dist[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    inv = [np.where(V[:, j] != 0)[0] for j in range(n)]
    jac = np.zeros((nq, n), np.float32)
    for i in range(nq):
        tmin = np.zeros(n, np.float32)
        nz = np.where(V[i] != 0)[0]
        for j in nz:
            tmin[inv[j]] += np.minimum(V[i, j], V[inv[j], j])
        jac[i] = 1 - tmin / (2 - tmin)
    return (jac * (1 - lam) + dist[:nq] * lam)[:, nq:]


def evaluate(T, Q, G, dist=None):
    S = Q @ G.T if dist is None else -dist
    gids = np.array([t["gid"] for t in T])
    cam = np.array([t["cam"] for t in T])
    r1, r5, aps = [], [], []
    for i, q in enumerate(T):
        # Match the reference: exclude same-camera items at scoring time.
        v = np.where(cam != q["cam"])[0]
        pos = gids[v] == q["gid"]
        if not pos.any():
            continue
        hits = pos[np.argsort(-S[i, v])]
        r1.append(hits[0])
        r5.append(hits[:5].any())
        rk = np.where(hits)[0] + 1
        aps.append(np.mean(np.arange(1, len(rk) + 1) / rk))
    if not aps:
        raise ValueError("No query has a ground-truth match in another camera")
    return dict(R1=float(np.mean(r1)), R5=float(np.mean(r5)), mAP=float(np.mean(aps)))


def tracklet_features(index, embeddings):
    if embeddings.ndim != 2 or len(index) != len(embeddings) or not np.isfinite(embeddings).all():
        raise ValueError("Crop index and embeddings must align and contain finite vectors")
    groups = defaultdict(list)
    for i, row in enumerate(index):
        groups[row["cam"], row["tid"]].append(i)
    tracklets, queries, gallery = [], [], []
    for (camera, track_id), indices in groups.items():
        indices.sort(key=lambda i: index[i]["frame"])
        areas = np.array([index[i]["box"][2] * index[i]["box"][3] for i in indices])
        tracklets.append(dict(cam=camera, gid=track_id))
        # One representative crop is the query. The gallery uses the whole tracklet.
        queries.append(embeddings[indices[int(np.argmax(areas))]])
        gallery.append(l2n((embeddings[indices] * (areas / areas.sum())[:, None]).sum(0)))
    return tracklets, np.stack(queries), np.stack(gallery)


def score_method(method, data, params):
    tracklets, query, gallery = data
    if method == "centering":
        mean = gallery.mean(0)
        return evaluate(tracklets, l2n(query - mean), l2n(gallery - mean))
    if method == "alphaQE":
        return evaluate(tracklets, qe(query, gallery, **params), gallery)
    if method == "DBA":
        return evaluate(tracklets, query, dba(gallery, **params))
    if method == "k-reciprocal":
        return evaluate(tracklets, query, gallery, dist=k_reciprocal(query, gallery, **params))
    return evaluate(tracklets, query, gallery)


def compare(indices, embeddings):
    features = {scene: tracklet_features(indices[scene], embeddings[scene]) for scene in SPLITS}
    results = {}
    for method, grid in GRIDS.items():
        # Select once on S02 and keep those settings fixed when scoring S05.
        best = max(grid, key=lambda params: score_method(method, features["S02"], params)["mAP"])
        results[method] = {scene: score_method(method, data, best) for scene, data in features.items()}
        results[method]["params"] = best
    return results
