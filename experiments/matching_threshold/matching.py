"""Matching methods of photo search, in the form the search demo can run: one query embedding at a time, the camera of the
query unknown.

Every method is split in two parts:
  prepare(G, cams, **params) -> state    offline part; may use the whole gallery: the sighting embeddings G [N, D] (unit
                                         length) and their cameras cams [N]. In the demo it runs once per index.
  score(q, state, allowed=None) -> [N]   query part; sees one query embedding q [D] and the state, and returns one score per
                                         sighting (higher = better). `allowed` (boolean [N]) restricts the neighbour search
                                         of the query-side methods to these sightings (supplementary variant of the
                                         evaluation); the ranking itself is cut by the evaluator.
No method sees another query or the camera of the query. The evaluator calls score() once per query.

Methods (matching_postprocessing = experiments/matching_postprocessing, whose implementations these follow):
  cosine          dot product of the unit-length query and sighting embeddings (vehicle_search.search.cosine, the scoring
                  of the demo)
  centering       global mean-centering: the gallery mean is subtracted from the query and every sighting, both are
                  re-normalised
  camera_mean     camera-mean centering with the query camera unknown: every sighting loses `strength` x the mean of its
                  camera, the query loses `strength` x the global gallery mean (matching_postprocessing,
                  camera_mean(..., query_camera_known=False))
  dba             database-side augmentation: each sighting becomes the normalised sum of itself and its k nearest
                  sightings, weighted by max(cosine, 0) ** alpha
  xcam_dba        cross-camera DBA: as dba, but the k neighbours are taken from the other cameras only (fewer than k
                  sightings in other cameras: all of them; vehicle_search.search.xcam_dba_gallery for one scenario)
  camera_mean_xcam_dba  camera_mean followed by xcam_dba on the centred sightings (the best combination of
                  matching_postprocessing, here with the query camera unknown)
  alpha_qe        alpha query expansion: the query becomes the normalised sum of itself and its k nearest sightings,
                  weighted by max(cosine, 0) ** alpha
  diffusion       graph diffusion (DEx, Eqs. 9-10): symmetric k-nearest-neighbour graph of the sightings with a cubic
                  cosine kernel, built offline; the query seeds its kq nearest sightings (cubic kernel, L1-normalised)
                  and the scores are 25 rounds of f <- alpha S f + (1 - alpha) y
  k_reciprocal    k-reciprocal re-ranking (Zhong et al. 2017) for one query: the neighbour lists, reciprocal sets and
                  encodings of the sightings are computed offline on the gallery alone; the query's reciprocal set, its
                  encoding with local query expansion (k2) and its Jaccard distance to every sighting are computed at
                  query time. score = -((1 - lam) Jaccard distance + lam row-normalised distance). The difference to the
                  batch algorithm, in which the query also enters the neighbour lists of the sightings, is that the
                  sightings' sets never contain the query (k_reciprocal_exact computes the batch algorithm for one
                  query, for reference).
"""
from types import SimpleNamespace

import numpy as np
import scipy.sparse

from vehicle_search.search import cosine as _vs_cosine


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _top(s, k, allowed=None, largest=True):
    """Indices of the k best entries of s (stable: ties in index order), within `allowed` if given."""
    idx = np.arange(len(s)) if allowed is None else np.flatnonzero(allowed)
    o = np.argsort(-s[idx] if largest else s[idx], kind="stable")
    return idx[o[:k]]


# ── cosine ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def prep_cosine(G, cams):
    return dict(G=np.ascontiguousarray(G, np.float32))


def score_cosine(q, st, allowed=None):
    return _vs_cosine(np.ascontiguousarray(q, np.float32)[None], SimpleNamespace(embeddings=st["G"]))[0].astype(np.float64)


# ── centering ──────────────────────────────────────────────────────────────────────────────────────────────────────
def prep_centering(G, cams):
    G = np.asarray(G, np.float64)
    m = G.mean(0)
    return dict(G=l2n(G - m), shift=m)


def score_shifted(q, st, allowed=None):
    return st["G"] @ l2n(np.asarray(q, np.float64) - st["shift"])


def _camera_mean(G, cams, strength):
    G = np.asarray(G, np.float64)
    m = G.mean(0)
    out = G.copy()
    for c in np.unique(cams):
        r = cams == c
        out[r] -= strength * G[r].mean(0)
    return l2n(out), strength * m


def prep_camera_mean(G, cams, strength):
    Gc, shift = _camera_mean(G, cams, strength)
    return dict(G=Gc, shift=shift)


# ── database-side augmentation ─────────────────────────────────────────────────────────────────────────────────────
def _positive(alpha):
    """The weights max(cosine, 0) ** alpha need alpha > 0: 0 ** 0 == 1 would weight neighbours of negative cosine by 1."""
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha!r}")


def _dba(G, k, alpha):
    _positive(alpha)
    S = G @ G.T
    top = np.argsort(-S, axis=1, kind="stable")[:, :k + 1]  # itself first
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return l2n((G[top] * w[..., None]).sum(1))


def _xcam_dba(G, cams, k, alpha):
    _positive(alpha)
    S = G @ G.T
    ok = cams[:, None] != cams[None, :]
    nb = np.argsort(-np.where(ok, S, -np.inf), axis=1, kind="stable")[:, :k]
    top = np.c_[np.arange(len(G)), nb]  # itself + k neighbours of other cameras
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    w[:, 1:] *= np.take_along_axis(ok, nb, 1)  # fewer than k sightings of other cameras: only those (as vehicle_search)
    return l2n((G[top] * w[..., None]).sum(1))


def prep_dba(G, cams, k, alpha):
    return dict(G=_dba(np.asarray(G, np.float64), k, alpha), shift=0.0)


def prep_xcam_dba(G, cams, k, alpha):
    return dict(G=_xcam_dba(np.asarray(G, np.float64), cams, k, alpha), shift=0.0)


def prep_camera_mean_xcam_dba(G, cams, strength, k, alpha):
    Gc, shift = _camera_mean(G, cams, strength)
    return dict(G=_xcam_dba(Gc, cams, k, alpha), shift=shift)


# ── alpha query expansion ──────────────────────────────────────────────────────────────────────────────────────────
def prep_alpha_qe(G, cams, k, alpha):
    _positive(alpha)
    return dict(G=np.asarray(G, np.float64), k=k, alpha=alpha)


def score_alpha_qe(q, st, allowed=None):
    G, q = st["G"], np.asarray(q, np.float64)
    s = G @ q
    top = _top(s, st["k"], allowed)
    w = np.clip(s[top], 0, None) ** st["alpha"]
    return G @ l2n(q + w @ G[top])


# ── graph diffusion ────────────────────────────────────────────────────────────────────────────────────────────────
def prep_diffusion(G, cams, k, kq, alpha, rounds=25):
    G = np.asarray(G, np.float64)
    sim = np.clip(G @ G.T, 0, None) ** 3
    np.fill_diagonal(sim, 0)
    nb = np.argsort(-sim, axis=1, kind="stable")[:, :min(k, len(G) - 1)]
    A = np.zeros_like(sim)
    np.put_along_axis(A, nb, np.take_along_axis(sim, nb, 1), 1)
    A = (A + A.T) / 2
    d = 1 / np.sqrt(np.maximum(A.sum(1), 1e-12))
    return dict(G=G, S=scipy.sparse.csr_matrix(d[:, None] * A * d[None, :]), kq=kq, alpha=alpha, rounds=rounds)


def score_diffusion(q, st, allowed=None):
    G = st["G"]
    init = np.clip(G @ np.asarray(q, np.float64), 0, None) ** 3
    top = _top(init, min(st["kq"], len(G)), allowed)
    y = np.zeros(len(G))
    y[top] = init[top]
    y /= max(y.sum(), 1e-12)
    f = y.copy()
    for _ in range(st["rounds"]):
        f = st["alpha"] * (st["S"] @ f) + (1 - st["alpha"]) * y
    return f


# ── k-reciprocal re-ranking ────────────────────────────────────────────────────────────────────────────────────────
def _dist(A, B):
    return np.clip(2 - 2 * A @ B.T, 0, None)  # squared Euclidean distance of unit vectors


def _recip(rank, i, kk):
    """k-reciprocal neighbours of i: the members of its kk + 1 nearest whose own kk + 1 nearest contain i."""
    fwd = rank[i, :kk + 1]
    return fwd[(rank[fwd, :kk + 1] == i).any(1)]


def _encode(i, Dn, Rk, Rh):
    """V_i: the k-reciprocal set of i expanded by the half-size sets of its members, weighted exp(-distance), sum 1."""
    exp = Rk[i]
    for c in Rk[i]:
        rc = Rh[c]
        if len(np.intersect1d(rc, Rk[i])) > 2 / 3 * len(rc):
            exp = np.append(exp, rc)
    exp = np.unique(exp)
    w = np.exp(-Dn[i, exp])
    return exp, w / w.sum()


def prep_k_reciprocal(G, cams, k1, k2, lam):
    G = np.asarray(G, np.float64)
    n = len(G)
    D = _dist(G, G)
    np.fill_diagonal(D, 0)
    Dn = D / np.maximum(D.max(1, keepdims=True), 1e-12)  # each row by its maximum (Zhong et al.); the ranking is unchanged
    rank = np.argsort(D, axis=1, kind="stable")[:, :k1 + 1]
    h = int(np.around(k1 / 2))
    Rk = [_recip(rank, i, k1) for i in range(n)]
    Rh = [_recip(rank, i, h) for i in range(n)]
    V = np.zeros((n, n))
    for i in range(n):
        e, w = _encode(i, Dn, Rk, Rh)
        V[i, e] = w
    Vk2 = V.copy() if k2 == 1 else sum(V[rank[:, t]] for t in range(k2)) / k2  # local query expansion of the sightings
    return dict(G=G, V=V, Vk2=Vk2, Rh=Rh, kth=D[np.arange(n), rank[:, k1]], k1=k1, k2=k2, lam=lam)


def score_k_reciprocal(q, st, allowed=None):
    G, k1, k2, lam = st["G"], st["k1"], st["k2"], st["lam"]
    d = _dist(np.asarray(q, np.float64)[None], G)[0]
    order = _top(d, len(d), allowed, largest=False)
    fwd = order[:k1]  # the query's k1 nearest sightings (the query itself is the first of its k1 + 1 nearest)
    Rq = fwd[d[fwd] <= st["kth"][fwd]]  # reciprocal: the query is among the k1 + 1 nearest of the sighting (ties: query first)
    exp = Rq
    for c in Rq:
        rc = st["Rh"][c]  # half-size reciprocal set of the sighting, from the gallery alone (never contains the query)
        if len(np.intersect1d(rc, Rq)) > 2 / 3 * len(rc):
            exp = np.append(exp, rc)
    exp = np.unique(exp)
    dn = d / max(d.max(), 1e-12)  # the query's row of the distance matrix over [query; gallery], by its maximum
    w = np.exp(-dn[exp])
    z = 1.0 + w.sum()  # + the query itself (distance 0, weight 1)
    vq = np.zeros(len(G))
    vq[exp] = w / z
    vself = 1.0 / z
    if k2 > 1:  # local query expansion: mean of the encodings of the query and its k2 - 1 nearest sightings
        vq = (vq + st["V"][order[:k2 - 1]].sum(0)) / k2
        vself = vself / k2
    nz = np.flatnonzero(vq)
    sim = np.minimum(vq[nz][None, :], st["Vk2"][:, nz]).sum(1)  # the sightings' encodings have no weight on the query
    jac = 1 - sim / (2 - sim)
    return -((1 - lam) * jac + lam * dn)


def k_reciprocal_exact(q, G, k1, k2, lam, allowed=None):
    """The batch k-reciprocal algorithm (Zhong et al. 2017) applied to the query together with the gallery, i.e. with the
    query also entering the neighbour lists and encodings of the sightings -> [N] scores. Reference only: it builds the
    whole (N + 1) x (N + 1) structure for every query. `allowed` restricts the query's own neighbour list."""
    X = np.r_[np.asarray(q, np.float64)[None], np.asarray(G, np.float64)]
    n = len(X)
    D = _dist(X, X)
    np.fill_diagonal(D, 0)
    Dn = D / np.maximum(D.max(1, keepdims=True), 1e-12)
    rank = np.argsort(D, axis=1, kind="stable")[:, :k1 + 1]
    if allowed is not None:
        ok = np.r_[True, allowed]
        rank[0] = np.r_[0, 1 + _top(D[0, 1:], k1, allowed, largest=False)]
        assert ok[rank[0]].all()
    h = int(np.around(k1 / 2))
    Rk = [_recip(rank, i, k1) for i in range(n)]
    Rh = [_recip(rank, i, h) for i in range(n)]
    V = np.zeros((n, n))
    for i in range(n):
        e, w = _encode(i, Dn, Rk, Rh)
        V[i, e] = w
    if k2 > 1:
        V = sum(V[rank[:, t]] for t in range(k2)) / k2
    nz = np.flatnonzero(V[0])
    sim = np.minimum(V[0, nz][None, :], V[1:, nz]).sum(1)
    jac = 1 - sim / (2 - sim)
    return -((1 - lam) * jac + lam * Dn[0, 1:])


# ── registry ───────────────────────────────────────────────────────────────────────────────────────────────────────
# name -> (prepare, score, grid, query-time cost beyond a dot product with a precomputed gallery)
# Grids: those of experiments/matching_postprocessing where it has one (C5 grids for DBA, alpha QE and k-reciprocal, the
# camera-mean strengths and the diffusion grid of its November 30 run); the DBA grid also serves cross-camera DBA and the
# combination, for which that experiment kept k = 5, alpha = 3 fixed.
DBA_GRID = [dict(k=k, alpha=a) for k in (2, 3, 5) for a in (1, 3)]
STRENGTHS = (0, 0.25, 0.5, 0.75, 1)
METHODS = {
    "cosine": (prep_cosine, score_cosine, [{}], False),
    "centering": (prep_centering, score_shifted, [{}], False),
    "camera_mean": (prep_camera_mean, score_shifted, [dict(strength=s) for s in STRENGTHS], False),
    "dba": (prep_dba, score_shifted, DBA_GRID, False),
    "xcam_dba": (prep_xcam_dba, score_shifted, DBA_GRID, False),
    "camera_mean_xcam_dba": (prep_camera_mean_xcam_dba, score_shifted, [dict(strength=s, **p) for s in STRENGTHS for p in DBA_GRID], False),
    "alpha_qe": (prep_alpha_qe, score_alpha_qe, [dict(k=k, alpha=a) for k in (3, 5, 10) for a in (1, 3)], True),
    "diffusion": (prep_diffusion, score_diffusion,
                  [dict(k=k, kq=kq, alpha=a, rounds=25) for k in (5, 10, 25, 50) for kq in (5, 25) for a in (0.5, 0.95)], True),
    "k_reciprocal": (prep_k_reciprocal, score_k_reciprocal,
                     [dict(k1=k1, k2=k2, lam=lam) for k1 in (10, 20) for k2 in (3, 6) for lam in (0.3, 0.6)], True),
}
# simplicity order of the selection rule (simplest first)
SIMPLICITY = ("cosine", "centering", "camera_mean", "dba", "xcam_dba", "camera_mean_xcam_dba", "alpha_qe", "diffusion", "k_reciprocal")
QUERY_SIDE = ("alpha_qe", "diffusion", "k_reciprocal")  # methods with a neighbour search of the query
LABEL = {"cosine": "Cosine", "centering": "Global mean-centering", "camera_mean": "Camera-mean centering",
         "dba": "DBA", "xcam_dba": "Cross-camera DBA", "camera_mean_xcam_dba": "Camera-mean centering + cross-camera DBA",
         "alpha_qe": "Alpha query expansion", "diffusion": "Graph diffusion", "k_reciprocal": "k-reciprocal re-ranking"}
assert tuple(METHODS) == SIMPLICITY


def prepare(method, G, cams, params):
    return METHODS[method][0](G, np.asarray(cams), **params)


def score(method, q, state, allowed=None):
    return METHODS[method][1](q, state, allowed)
