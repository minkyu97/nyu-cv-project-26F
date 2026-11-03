"""Exp 5c: multi-camera association (MTMC) = route reconstruction for every vehicle.

Detected tracklets (exp5a) are merged across cameras by constrained average-linkage clustering:
  - appearance: cosine similarity of tracklet mean embeddings (avg linkage >= tau)
  - time: camera-pair transition-time prior learned from the training scenario's GT (common.learn_time_prior)
  - consistency: a cluster may not hold two time-overlapping tracklets from the same camera
Clusters spanning >= 2 cameras become global vehicle ids. Evaluated with MTMC IDF1 (all cameras jointly,
as in the AI City eval) on S02 (tau tuned) and S05 (held out). Ablations: global time window, appearance only.
"""
import argparse
import collections
import json
import os

import numpy as np

from common import OUT, ROOT, TRAIN_FOR, cams, global_time, iou_matrix, learn_time_prior, load_gt, save_json, time_ok

ap = argparse.ArgumentParser()
ap.add_argument("--pred-crops", default=os.path.join(ROOT, "cache", "crops_pred"))
ap.add_argument("--tracks", default=os.path.join(OUT, "exp2_tracks", "yolo26x_640_bytetrack_filtered"))
ap.add_argument("--model", default="clipreid_pt_c05")
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--test-max-frame", type=int, default=None)
args = ap.parse_args()


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load(scen):
    index = json.load(open(os.path.join(args.pred_crops, f"index_{scen}.json")))
    E = np.load(os.path.join(args.pred_crops, "emb", f"{args.model}_{scen}.npy"))
    groups = collections.defaultdict(list)
    for i, r in enumerate(index):
        groups[(r["cam"], r["tid"])].append(i)
    T = []
    for (cam, tid), idx in groups.items():
        r0 = index[idx[0]]
        T.append(dict(cam=cam, tid=tid, emb=l2n(E[idx].mean(0)),
                      t0=float(global_time(scen, cam, r0["tr_first"])), t1=float(global_time(scen, cam, r0["tr_last"]))))
    return T


def cluster(T, tau, prior, mode):
    n = len(T)
    X = np.stack([t["emb"] for t in T])
    S = X @ X.T
    cam = np.array([t["cam"] for t in T])
    t0 = np.array([t["t0"] for t in T])
    t1 = np.array([t["t1"] for t in T])
    gap = np.maximum(0, np.maximum(t0[None] - t1[:, None], t0[:, None] - t1[None]))
    cand = (S >= tau) & (cam[None] != cam[:, None])
    iu = np.argwhere(np.triu(cand, 1))
    if mode is not None:
        iu = iu[[time_ok(T[i], T[j], prior, mode) for i, j in iu]] if len(iu) else iu
    iu = iu[np.argsort(-S[iu[:, 0], iu[:, 1]])]
    parent = list(range(n))
    members = {i: [i] for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in iu:
        a, b = find(i), find(j)
        if a == b:
            continue
        A, B = members[a], members[b]
        if S[np.ix_(A, B)].mean() < tau:
            continue
        ok = True  # same camera inside one cluster only if not overlapping in time
        for p in A:
            for q in B:
                if cam[p] == cam[q] and gap[p, q] == 0:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        parent[b] = a
        members[a] = A + B
        del members[b]
    return [m for m in members.values() if len({cam[i] for i in m}) >= 2]


def mtmc_idf1(scen, T, clusters):
    import motmetrics as mm

    tracks = {c: np.load(os.path.join(args.tracks, f"{scen}_{c}.npy")) for c in cams(scen)
              if os.path.exists(os.path.join(args.tracks, f"{scen}_{c}.npy"))}
    pred = collections.defaultdict(list)  # (cam, frame) -> rows [gid, x, y, w, h]
    for gid, m in enumerate(clusters):
        for i in m:
            t = T[i]
            rows = tracks[t["cam"]][tracks[t["cam"]][:, 1] == t["tid"]]
            for r in rows:
                pred[(t["cam"], int(r[0]))].append([gid, *r[2:6]])
    acc = mm.MOTAccumulator(auto_id=False)
    key = 0
    for ci, c in enumerate(cams(scen)):
        gt = load_gt(scen, c)
        if scen == args.test and args.test_max_frame:
            gt = gt[gt[:, 0] <= args.test_max_frame]
        frames = set(gt[:, 0].astype(int)) | {f for (cc, f) in pred if cc == c}
        gbf = collections.defaultdict(list)
        for r in gt:
            gbf[int(r[0])].append(r)
        for f in sorted(frames):
            g = np.array(gbf.get(f, []), float).reshape(-1, 6)
            p = np.array(pred.get((c, f), []), float).reshape(-1, 5)
            ious = iou_matrix(g[:, 2:6], p[:, 1:5])
            acc.update(g[:, 1].astype(int).tolist(), p[:, 0].astype(int).tolist(),
                       np.where(ious >= 0.3, 1 - ious, np.nan), frameid=key)
            key += 1
    s = mm.metrics.create().compute(acc, metrics=["idf1", "idp", "idr"], name="x")
    return {k: float(s[k].iloc[0]) for k in s.columns}


priors = {s: learn_time_prior(TRAIN_FOR[s]) for s in (args.val, args.test)}
res = {"model": args.model}
Tv, Tt = load(args.val), load(args.test)
for name, mode in (("appearance+camera_pair_time", "pair"), ("appearance+global_time", "global"), ("appearance_only", None)):
    best, tried = None, set()

    def trial(tau):
        global best
        tau = round(float(tau), 3)
        if tau in tried or tau >= 1:
            return
        tried.add(tau)
        cl = cluster(Tv, tau, priors[args.val], mode)
        m = mtmc_idf1(args.val, Tv, cl)
        print(f"  [{name}] {args.val} tau={tau:.3f}: IDF1 {m['idf1']:.3f} IDP {m['idp']:.3f} IDR {m['idr']:.3f} clusters {len(cl)}", flush=True)
        if best is None or m["idf1"] > best[1]["idf1"]:
            best = (tau, m, len(cl))

    for tau in np.arange(0.50, 0.99, 0.04):  # coarse
        trial(tau)
    for tau in best[0] + np.arange(-0.03, 0.031, 0.01):  # refine around the best coarse value
        trial(tau)
    cl = cluster(Tt, best[0], priors[args.test], mode)
    mt = mtmc_idf1(args.test, Tt, cl)
    res[name] = {"tau": best[0], args.val: best[1], args.test: mt, "clusters_test": len(cl)}
    print(f"[{name}] tau={best[0]:.2f} {args.val} IDF1 {best[1]['idf1']:.3f} | {args.test} IDF1 {mt['idf1']:.3f} "
          f"IDP {mt['idp']:.3f} IDR {mt['idr']:.3f} clusters {len(cl)}", flush=True)
save_json(res, f"exp5c_mtmc_{args.model}_{args.val}_{args.test}.json")
