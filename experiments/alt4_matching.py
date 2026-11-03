"""Alt C4-C6: what to do *around* the embedding, compared on GT tracklets (S02 tunes, S05 reports).

C4 tracklet aggregation : mean | box-area weighted (current) | quality weighted (area x not-truncated x sharpness)
C5 matching             : cosine (current) | mean-centering | alpha-QE (query expansion) | DBA (database-side
                          augmentation) | k-reciprocal re-ranking (Zhong et al. CVPR'17)
C6 time prior           : none | hard camera-pair window (current) | soft camera-pair KDE log-prior; the KDE and its
                          weight are fitted on S04 only (half of the vehicles fit the KDE, the other half tune lambda)
Image queries = largest crop of each GT tracklet (as in exp4c); gallery = tracklets of the other cameras.
"""
import argparse
import collections
import json
import os

import cv2
import numpy as np

from common import ROOT, TRAIN_FOR, cams, global_time, learn_time_prior, load_gt, save_json, time_ok, video_path
from rerank import k_reciprocal

ap = argparse.ArgumentParser()
ap.add_argument("--crops", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--models", nargs="+", default=["clipreid_pt_c05", "siglip2_reid", "clip_b16"])
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--tag", default="", help="suffix for the output json")
args = ap.parse_args()


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


_frame_size = {}


def frame_size(scen, cam):
    if (scen, cam) not in _frame_size:
        cap = cv2.VideoCapture(video_path(scen, cam))
        _frame_size[(scen, cam)] = (int(cap.get(3)), int(cap.get(4)))
        cap.release()
    return _frame_size[(scen, cam)]


_sharp = {}


def sharpness(path):
    if path not in _sharp:
        g = cv2.imread(os.path.join(args.crops, path), cv2.IMREAD_GRAYSCALE)
        _sharp[path] = float(cv2.Laplacian(g, cv2.CV_32F).var()) if g is not None else 0.0
    return _sharp[path]


def load(scen, model):
    index = json.load(open(os.path.join(args.crops, f"index_{scen}.json")))
    E = np.load(os.path.join(args.crops, "emb", f"{model}_{scen}.npy"))
    groups = collections.defaultdict(list)
    for i, r in enumerate(index):
        groups[(r["cam"], r["tid"])].append(i)
    T = []
    for (cam, tid), idx in groups.items():
        idx = sorted(idx, key=lambda i: index[i]["frame"])
        W, H = frame_size(scen, cam)
        area = np.array([index[i]["box"][2] * index[i]["box"][3] for i in idx])
        trunc = np.array([(b[0] <= 2) or (b[1] <= 2) or (b[0] + b[2] >= W - 2) or (b[1] + b[3] >= H - 2)
                          for b in (index[i]["box"] for i in idx)])
        sh = np.array([sharpness(index[i]["path"]) for i in idx])
        q = area * np.where(trunc, 0.3, 1.0) * np.sqrt(sh / max(sh.max(), 1e-6))
        r0 = index[idx[0]]
        T.append(dict(cam=cam, gid=tid, q_img=E[idx[int(np.argmax(area))]], mean=l2n(E[idx].mean(0)),
                      wmean=l2n((E[idx] * (area / area.sum())[:, None]).sum(0)),
                      qmean=l2n((E[idx] * (q / max(q.sum(), 1e-9))[:, None]).sum(0)),
                      t0=float(global_time(scen, cam, r0["tr_first"])), t1=float(global_time(scen, cam, r0["tr_last"]))))
    return T


# ── C5 post-processing on (Q, G) feature matrices ────────────────────────────────────────────────────────────────
def qe(Q, G, k, alpha):
    S = Q @ G.T
    top = np.argsort(-S, 1)[:, :k]
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return l2n(Q + (G[top] * w[..., None]).sum(1))


def dba(G, k, alpha):
    S = G @ G.T
    top = np.argsort(-S, 1)[:, : k + 1]  # includes itself
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return l2n((G[top] * w[..., None]).sum(1))


# ── C6 soft time prior ───────────────────────────────────────────────────────────────────────────────────────────
def tracklets_gt_times(scen):
    out = []
    for c in cams(scen):
        g = load_gt(scen, c)
        for i in np.unique(g[:, 1]):
            f = g[g[:, 1] == i, 0]
            out.append(dict(cam=c, gid=int(i), t0=float(global_time(scen, c, f.min())), t1=float(global_time(scen, c, f.max()))))
    return out


def fit_kde(trk, keep_gid=None):
    """Per ordered camera pair: centre-time differences of the same vehicle (KDE samples) + global |gap| scale."""
    pair = collections.defaultdict(list)
    gaps = []
    for a in trk:
        for b in trk:
            if a["gid"] == b["gid"] and a["cam"] != b["cam"] and (keep_gid is None or a["gid"] in keep_gid):
                pair[(a["cam"], b["cam"])].append((b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2)
                gaps.append(max(0.0, b["t0"] - a["t1"], a["t0"] - b["t1"]))
    kde = {}
    for k, v in pair.items():
        v = np.array(v)
        h = max(3.0, 0.2 * v.std())
        peak = np.exp(-0.5 * ((v[:, None] - v[None]) / h) ** 2).sum(0).max()
        kde[k] = (v, h, peak)
    return kde, float(np.mean(gaps)) if gaps else 30.0


def log_prior(q, g, kde, eps=1e-3):
    """log of the (peak-normalised) density of the observed centre-time difference for this camera pair, in [log eps, 0]."""
    d = (g["t0"] + g["t1"]) / 2 - (q["t0"] + q["t1"]) / 2
    k = kde[0].get((q["cam"], g["cam"]))
    if k is None or len(k[0]) < 2:  # unseen pair: exponential in the temporal gap, scale from training
        gap = max(0.0, g["t0"] - q["t1"], q["t0"] - g["t1"])
        return max(np.log(eps), -gap / kde[1])
    samples, h, peak = k
    return float(np.log(np.exp(-0.5 * ((d - samples) / h) ** 2).sum() / peak + eps))


# ── evaluation ───────────────────────────────────────────────────────────────────────────────────────────────────
def evaluate(T, Q, G, score=None, dist=None):
    S = (Q @ G.T) if score is None else score
    if dist is not None:
        S = -dist
    gids = np.array([t["gid"] for t in T])
    cam = np.array([t["cam"] for t in T])
    r1, r5, aps = [], [], []
    for i, q in enumerate(T):
        v = np.where(cam != q["cam"])[0]
        pos = gids[v] == q["gid"]
        if not pos.any():
            continue
        hits = pos[np.argsort(-S[i, v])]
        r1.append(hits[0])
        r5.append(hits[:5].any())
        rk = np.where(hits)[0] + 1
        aps.append(np.mean(np.arange(1, len(rk) + 1) / rk))
    return dict(R1=float(np.mean(r1)), R5=float(np.mean(r5)), mAP=float(np.mean(aps)))


def fmt(m):
    return f"{m['R1']:.3f}/{m['R5']:.3f}/{m['mAP']:.3f}"


results = {}
for model in args.models:
    res = collections.defaultdict(dict)
    data = {s: load(s, model) for s in (args.val, args.test)}
    # C4 aggregation (image query -> tracklet)
    for agg in ("mean", "wmean", "qmean"):
        for s, T in data.items():
            res[f"C4 img->{agg}"][s] = evaluate(T, np.stack([t["q_img"] for t in T]), np.stack([t[agg] for t in T]))
    # C5 post-processing (image query -> wmean gallery); hyper-parameters picked on the validation scenario
    grids = {"alphaQE": [dict(k=k, alpha=a) for k in (3, 5, 10) for a in (1, 3)],
             "DBA": [dict(k=k, alpha=a) for k in (2, 3, 5) for a in (1, 3)],
             "k-reciprocal": [dict(k1=k1, k2=k2, lam=l) for k1 in (10, 20) for k2 in (3, 6) for l in (0.3, 0.6)],
             "centering": [dict()], "none": [dict()]}

    def apply(method, T, p):
        Q, G = np.stack([t["q_img"] for t in T]), np.stack([t["wmean"] for t in T])
        if method == "centering":
            mu = G.mean(0)
            return evaluate(T, l2n(Q - mu), l2n(G - mu))
        if method == "alphaQE":
            return evaluate(T, qe(Q, G, **p), G)
        if method == "DBA":
            return evaluate(T, Q, dba(G, **p))
        if method == "k-reciprocal":
            return evaluate(T, Q, G, dist=k_reciprocal(Q, G, **p))
        return evaluate(T, Q, G)

    for method, grid in grids.items():
        best = max(grid, key=lambda p: apply(method, data[args.val], p)["mAP"])
        for s, T in data.items():
            res[f"C5 {method}"][s] = apply(method, T, best)
        res[f"C5 {method}"]["params"] = best
    # C6 time prior (tracklet query -> tracklet, area-weighted), prior fitted on the training scenario of each split
    for s, T in data.items():
        Q = G = np.stack([t["wmean"] for t in T])
        S0 = Q @ G.T
        res["C6 none"][s] = evaluate(T, Q, G)
        hard = learn_time_prior(TRAIN_FOR[s])
        pen = np.array([[0.0 if time_ok(a, b, hard, "pair") else -10.0 for b in T] for a in T])
        res["C6 hard window (current)"][s] = evaluate(T, Q, G, score=S0 + pen)
        # soft prior for this split: KDE fitted on its full training scenario; lambda is tuned on S04 below
        kde_full = fit_kde([t for sc in TRAIN_FOR[s] for t in tracklets_gt_times(sc)])
        res["C6 _logprior"][s] = np.array([[log_prior(a, b, kde_full) for b in T] for a in T])
    # tune lambda on S04: KDE from half the vehicles, evaluate on the other half (needs S04 embeddings of this model)
    s04_emb = os.path.join(args.crops, "emb", f"{model}_S04.npy")
    lam_best = None
    if os.path.exists(s04_emb):
        T4 = load("S04", model)
        tr4 = tracklets_gt_times("S04")
        g4 = sorted({t["gid"] for t in tr4})
        half = set(np.random.default_rng(0).choice(g4, len(g4) // 2, replace=False).tolist())
        kde_half = fit_kde(tr4, keep_gid=half)
        Tb = [t for t in T4 if t["gid"] not in half]
        Qb = np.stack([t["wmean"] for t in Tb])
        LPb = np.array([[log_prior(a, b, kde_half) for b in Tb] for a in Tb])
        scores = {lam: evaluate(Tb, Qb, Qb, score=Qb @ Qb.T + lam * LPb)["mAP"] for lam in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)}
        lam_best = max(scores, key=scores.get)
        res["C6 soft KDE"]["lambda_tuning_S04_half"] = scores
    for s, T in data.items():
        LP = res["C6 _logprior"].pop(s)
        if lam_best is not None:
            Q = np.stack([t["wmean"] for t in T])
            res["C6 soft KDE"][s] = evaluate(T, Q, Q, score=Q @ Q.T + lam_best * LP)
    res["C6 soft KDE"]["lambda"] = lam_best
    del res["C6 _logprior"]
    results[model] = res
    print(f"\n== {model}  ({args.val} / {args.test}: R1/R5/mAP)")
    for k, v in res.items():
        extra = {kk: vv for kk, vv in v.items() if kk not in (args.val, args.test)}
        print(f"  {k:28} {fmt(v[args.val]) if args.val in v else '-':>20} | {fmt(v[args.test]) if args.test in v else '-':>20} {extra if extra else ''}", flush=True)
save_json(results, f"alt4_matching_{args.val}_{args.test}{args.tag}.json")
