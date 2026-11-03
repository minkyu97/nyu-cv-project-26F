"""Exp 4c: cross-camera Re-ID evaluation on GT tracklets (proposal metrics: Rank-1, Recall@5, mAP).

Settings (gallery = tracklets from *other* cameras of the same scenario):
  img->single : query = one crop (largest box of the tracklet, like a user photo); gallery tracklet = 1 middle crop
  img->mean   : gallery tracklet = L2-normalized mean of K crops (tracklet-level aggregation)
  img->max    : gallery tracklet score = max similarity over its K crops
  trk->mean   : query is also a tracklet (mean of K crops) -> MTMC-style association
  trk->mean+T : as above, but gallery restricted to tracklets within a synchronized time window (T from S02)
Threshold for "report a sighting" is tuned on S02 (validation) and applied to S05 (held-out).
"""
import argparse
import collections
import json
import os

import numpy as np

from common import ROOT, TRAIN_FOR, gap, global_time, learn_time_prior, save_json, time_ok

ap = argparse.ArgumentParser()
ap.add_argument("--crops", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--models", nargs="+", default=["dinov2_s", "dinov2_b", "dinov2_b_gem", "clip_b16", "clipreid_veri", "siglip2_reid"])
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--tag", default="gt")
args = ap.parse_args()


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load(scen, model, k=None):
    index = json.load(open(os.path.join(args.crops, f"index_{scen}.json")))
    E = np.load(os.path.join(args.crops, "emb", f"{model}_{scen}.npy"))
    groups = collections.defaultdict(list)
    for i, r in enumerate(index):
        groups[(r["cam"], r["tid"])].append(i)
    T = []
    for (cam, tid), idx in groups.items():
        idx = sorted(idx, key=lambda i: index[i]["frame"])
        if k is not None and len(idx) > k:
            idx = [idx[j] for j in np.linspace(0, len(idx) - 1, k).round().astype(int)]
        areas = [index[i]["box"][2] * index[i]["box"][3] for i in idx]
        r0 = index[idx[0]]
        T.append(dict(cam=cam, tid=tid, gid=r0.get("gid", tid),
                      q_img=E[idx[int(np.argmax(areas))]], g_single=E[idx[len(idx) // 2]],
                      mean=l2n(E[idx].mean(0)), crops=E[idx],
                      wmean=l2n((E[idx] * (np.array(areas) / np.sum(areas))[:, None]).sum(0)),
                      t0=float(global_time(scen, cam, r0["tr_first"])), t1=float(global_time(scen, cam, r0["tr_last"]))))
    return T


def evaluate(T, qkey, gkey, prior=None, mode=None):
    gids = np.array([t["gid"] for t in T])
    cams = np.array([t["cam"] for t in T])
    if gkey == "max":
        Q = np.stack([t[qkey] for t in T])
        S = np.full((len(T), len(T)), -1.0)
        for j, t in enumerate(T):
            S[:, j] = (Q @ t["crops"].T).max(1)
    else:
        S = np.stack([t[qkey] for t in T]) @ np.stack([t[gkey] for t in T]).T
    r1, r5, aps, pairs = [], [], [], []
    for i, q in enumerate(T):
        idx = np.where(cams != q["cam"])[0]
        pos = gids[idx] == q["gid"]
        if not pos.any():
            continue
        score = S[i, idx].copy()
        if mode in ("anchor", "confirmed"):
            # no query time: anchor the time prior on the top-1 sighting ("anchor"), or on the best-ranked correct
            # sighting, i.e. the first one a user would confirm in the demo ("confirmed", interactive upper bound)
            a = idx[int(np.argmax(score))] if mode == "anchor" else idx[np.argsort(-score)[np.argmax(pos[np.argsort(-score)])]]
            ok = np.array([j == a or time_ok(T[a], T[j], prior, "pair") for j in idx])
            score -= 10.0 * ~ok
        elif prior is not None:
            score -= 10.0 * ~np.array([time_ok(q, T[j], prior, mode) for j in idx])
        order = np.argsort(-score)
        hits = pos[order]
        r1.append(hits[0])
        r5.append(hits[:5].any())
        ranks = np.where(hits)[0] + 1
        aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
        pairs += list(zip(S[i, idx], pos))
    return dict(R1=float(np.mean(r1)), R5=float(np.mean(r5)), mAP=float(np.mean(aps)), n_queries=len(r1)), np.array(pairs)


def best_threshold(pairs):
    s, y = pairs[:, 0], pairs[:, 1].astype(bool)
    best = (0, 0.0)
    for th in np.quantile(s, np.linspace(0.5, 0.9999, 400)):
        tp = np.logical_and(y, s >= th).sum()
        p = tp / max((s >= th).sum(), 1)
        r = tp / max(y.sum(), 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        if f1 > best[1]:
            best = (float(th), float(f1))
    return best[0]


def prf(pairs, th):
    s, y = pairs[:, 0], pairs[:, 1].astype(bool)
    tp = np.logical_and(y, s >= th).sum()
    p = tp / max((s >= th).sum(), 1)
    r = tp / max(y.sum(), 1)
    return dict(precision=float(p), recall=float(r), f1=float(2 * p * r / max(p + r, 1e-9)))


results = {}
priors = {s_: learn_time_prior(TRAIN_FOR[s_]) for s_ in (args.val, args.test)}
for s_ in (args.val, args.test):
    T_ = load(s_, args.models[0])
    g_ = [gap(a, b) for a in T_ for b in T_ if a["gid"] == b["gid"] and a["cam"] != b["cam"]]
    results[f"{s_}_pos_gap_percentiles"] = {p: float(np.percentile(g_, p)) for p in (50, 90, 99, 100)}
    results[f"{s_}_time_prior"] = dict(train=TRAIN_FOR[s_], global_window_s=priors[s_][0], n_camera_pairs=len(priors[s_][1]))
    print(s_, "positive gaps (s):", results[f"{s_}_pos_gap_percentiles"], "| prior from", TRAIN_FOR[s_],
          f"window {priors[s_][0]:.1f}s, {len(priors[s_][1])} camera pairs")
results["time_window_s"] = priors[args.test][0]

hdr = f"{'model':16} {'setting':12} | " + " | ".join(f"{s:^20}" for s in (args.val, args.test))
print(hdr + "\n" + "-" * len(hdr))
for model in args.models:
    if not all(os.path.exists(os.path.join(args.crops, "emb", f"{model}_{s}.npy")) for s in (args.val, args.test)):
        continue
    res = {}
    data = {s: load(s, model) for s in (args.val, args.test)}
    for setting, (qk, gk, mode) in {"img->single": ("q_img", "g_single", None), "img->mean": ("q_img", "mean", None),
                                    "img->max": ("q_img", "max", None), "trk->mean": ("mean", "mean", None),
                                    "trk->mean+T": ("mean", "mean", "global"),
                                    "trk->mean+CL": ("mean", "mean", "pair"),
                                    "img->wmean": ("q_img", "wmean", None), "trk->wmean": ("wmean", "wmean", None),
                                    "trk->wmean+CL": ("wmean", "wmean", "pair"),
                                    "img->mean+anchor": ("q_img", "mean", "anchor"),
                                    "img->mean+confirmed": ("q_img", "mean", "confirmed")}.items():
        row = {}
        for s in (args.val, args.test):
            m, pairs = evaluate(data[s], qk, gk, priors[s] if mode else None, mode)
            row[s] = m
            if setting == "img->mean":
                row[s + "_pairs"] = pairs
        if setting == "img->mean":
            vp = row.pop(args.val + "_pairs")
            th = best_threshold(vp)
            row["threshold"] = th
            row["sighting_prf_test"] = prf(row.pop(args.test + "_pairs", vp), th)
        res[setting] = row
        print(f"{model:16} {setting:12} | " + " | ".join(
            f"R1 {row[s]['R1']:.3f} R5 {row[s]['R5']:.3f} mAP {row[s]['mAP']:.3f}" for s in (args.val, args.test)), flush=True)
    # effect of the number of crops aggregated per gallery tracklet
    res["k_sweep_img->mean"] = {}
    for k in (1, 3, 5, 10):
        Tk = load(args.test, model, k=k)
        res["k_sweep_img->mean"][k] = evaluate(Tk, "q_img", "mean")[0]
    print(f"{model:16} k-sweep ({args.test} img->mean mAP): " + ", ".join(
        f"k={k}: {v['mAP']:.3f}" for k, v in res["k_sweep_img->mean"].items()))
    print(f"{model:16} sighting threshold (from {args.val}) = {res['img->mean']['threshold']:.3f} -> {args.test} "
          f"P/R/F1 = " + "/".join(f"{v:.3f}" for v in res["img->mean"]["sighting_prf_test"].values()))
    results[model] = res
save_json(results, f"exp4_reid_{args.tag}_{args.val}_{args.test}.json")
