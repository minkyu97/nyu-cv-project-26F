"""k-reciprocal re-ranking (Zhong et al., CVPR 2017), shared by alt4_matching.py and arch_lib.search."""
import numpy as np


def k_reciprocal(Q, G, k1, k2, lam):
    """Standard k-reciprocal re-ranking (Zhong et al. 2017) -> distance matrix (nq, ng)."""
    feats = np.concatenate([Q, G])
    nq, n = len(Q), len(feats)
    dist = np.clip(2 - 2 * feats @ feats.T, 0, None)
    dist = dist / dist.max(0, keepdims=True)
    rank = np.argsort(dist, 1)
    V = np.zeros((n, n), np.float32)
    for i in range(n):
        fwd = rank[i, : k1 + 1]
        recip = fwd[np.any(rank[fwd, : k1 + 1] == i, 1)]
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
