"""Exp 5b: end-to-end image search (proposal demo setting) on *detected* tracklets.

Query  : one GT crop per GT tracklet (largest box), i.e. a photo of the vehicle taken by one camera.
Gallery: YOLO+ByteTrack tracklets (filtered, exp5a) from all *other* cameras, represented by the mean
         embedding of up to K crops. A gallery tracklet is correct if its majority GT id equals the query id.
Reported next to the GT-tracklet gallery (exp4) to separate detection/tracking errors from Re-ID errors.
"""
import argparse
import collections
import json
import os

import numpy as np

from common import OUT, ROOT, global_time, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--gt-crops", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--pred-crops", default=os.path.join(ROOT, "cache", "crops_pred"))
ap.add_argument("--labels", default=os.path.join(OUT, "exp2_tracks", "yolo26x_640_bytetrack_filtered"))
ap.add_argument("--models", nargs="+", default=["clipreid_veri", "siglip2_reid", "dinov2_b"])
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--test-max-frame", type=int, default=None, help="test scenario evaluated on frames <= this")
args = ap.parse_args()


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def tracklets(crops_dir, scen, model, labels=None, max_frame=None):
    index = json.load(open(os.path.join(crops_dir, f"index_{scen}.json")))
    E = np.load(os.path.join(crops_dir, "emb", f"{model}_{scen}.npy"))
    groups = collections.defaultdict(list)
    for i, r in enumerate(index):
        if max_frame is None or r["frame"] <= max_frame:
            groups[(r["cam"], r["tid"])].append(i)
    out = []
    for (cam, tid), idx in groups.items():
        areas = [index[i]["box"][2] * index[i]["box"][3] for i in idx]
        r0 = index[idx[0]]
        gid = tid if labels is None else labels.get(f"{cam}_{tid}", -1)
        out.append(dict(cam=cam, tid=tid, gid=gid, q=E[idx[int(np.argmax(areas))]], mean=l2n(E[idx].mean(0)),
                        t0=float(global_time(scen, cam, r0["tr_first"])),
                        t1=float(global_time(scen, cam, min(r0["tr_last"], max_frame or 10**9)))))
    return out


def run(scen, model, th=None, max_frame=None):
    Q = tracklets(args.gt_crops, scen, model, max_frame=max_frame)
    labels = json.load(open(os.path.join(args.labels, f"labels_{scen}.json")))
    G = tracklets(args.pred_crops, scen, model, labels)
    S = np.stack([q["q"] for q in Q]) @ np.stack([g["mean"] for g in G]).T
    g_gid = np.array([g["gid"] for g in G])
    g_cam = np.array([g["cam"] for g in G])
    r1, r5, aps, pairs, reachable = [], [], [], [], 0
    cam_found, cam_total = 0, 0
    for i, q in enumerate(Q):
        valid = g_cam != q["cam"]
        idx = np.where(valid)[0]
        pos = g_gid[idx] == q["gid"]
        true_cams = {c for c in g_cam[idx][pos]}
        if not pos.any():
            continue
        reachable += 1
        order = np.argsort(-S[i, idx])
        hits = pos[order]
        r1.append(hits[0])
        r5.append(hits[:5].any())
        ranks = np.where(hits)[0] + 1
        aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
        pairs += list(zip(S[i, idx], pos))
        if th is not None:
            found = {g_cam[idx][j] for j in range(len(idx)) if pos[j] and S[i, idx[j]] >= th}
            cam_found += len(found)
            cam_total += len(true_cams)
    pairs = np.array(pairs)
    res = dict(R1=float(np.mean(r1)), R5=float(np.mean(r5)), mAP=float(np.mean(aps)),
               queries=len(Q), queries_with_a_true_match_in_gallery=reachable, gallery_tracklets=len(G),
               gallery_labelled=int((g_gid >= 0).sum()))
    if th is None:  # choose the sighting threshold on validation (max F1 over query-gallery pairs)
        s, y = pairs[:, 0], pairs[:, 1].astype(bool)
        best = (0.0, -1)
        for t in np.quantile(s, np.linspace(0.5, 0.9999, 400)):
            tp = np.logical_and(y, s >= t).sum()
            p, r = tp / max((s >= t).sum(), 1), tp / max(y.sum(), 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            if f1 > best[1]:
                best = (float(t), f1)
        res["threshold"] = best[0]
    else:
        s, y = pairs[:, 0], pairs[:, 1].astype(bool)
        tp = np.logical_and(y, s >= th).sum()
        res["sighting_precision"] = float(tp / max((s >= th).sum(), 1))
        res["sighting_recall"] = float(tp / max(y.sum(), 1))
        res["camera_recall"] = cam_found / max(cam_total, 1)
    return res


out = {}
for model in args.models:
    if not os.path.exists(os.path.join(args.pred_crops, "emb", f"{model}_{args.test}.npy")):
        continue
    v = run(args.val, model)
    t = run(args.test, model, th=v["threshold"], max_frame=args.test_max_frame)
    out[model] = {args.val: v, args.test: t}
    print(f"{model:14} {args.val}: R1 {v['R1']:.3f} R5 {v['R5']:.3f} mAP {v['mAP']:.3f} th {v['threshold']:.3f} | "
          f"{args.test}: R1 {t['R1']:.3f} R5 {t['R5']:.3f} mAP {t['mAP']:.3f} sightP {t['sighting_precision']:.3f} "
          f"sightR {t['sighting_recall']:.3f} camR {t['camera_recall']:.3f} | reachable {t['queries_with_a_true_match_in_gallery']}/{t['queries']} "
          f"gallery {t['gallery_tracklets']} ({t['gallery_labelled']} labelled)", flush=True)
save_json(out, f"exp5b_pipeline_{args.val}_{args.test}.json")
