"""Alt E1-E3: end-to-end search architectures compared on a sampled benchmark (S05, all 19 cameras, frames 1-1000).

  E1 tracklet gallery (current) : detector + tracker -> filtered tracklets -> mean embedding of 5 crops
  E2 detection gallery          : no tracker; detections sampled at 1 fps, one embedding per detection
  E3 cluster gallery            : E1 tracklets merged across cameras first (exp5c clustering), query vs clusters
Same queries for all: the largest crop of every S05 GT tracklet visible in frames <= 1000; the query's own camera is
excluded. Gallery items are labelled with GT ids by IoU (as exp5a) for evaluation only.

Subcommands
  build-det : create the E2 crop set (cache/crops_e2e_det) from cached YOLO26x detections (alt1)
  eval      : compare E1/E2/E3 given embeddings of cache/crops_e2e_trk, cache/crops_e2e_det and cache/crops_gt
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT, ROOT, cams, global_time, iou_matrix, iter_frames, load_gt, load_roi, save_json, time_ok, video_path

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["build-det", "eval"])
ap.add_argument("--scen", default="S05")
ap.add_argument("--max-frame", type=int, default=1000)
ap.add_argument("--fps-sample", type=int, default=10, help="E2: keep every n-th frame (10 = 1 fps)")
ap.add_argument("--min-score", type=float, default=0.4)
ap.add_argument("--min-h", type=float, default=40)
ap.add_argument("--models", nargs="+", default=["clipreid_pt_c05", "siglip2_reid"])
ap.add_argument("--trk-crops", default=os.path.join(ROOT, "cache", "crops_e2e_trk"))
ap.add_argument("--det-crops", default=os.path.join(ROOT, "cache", "crops_e2e_det"))
ap.add_argument("--trk-labels", default=os.path.join(OUT, "alt", "e2e_trk_filtered"))
args = ap.parse_args()


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def label_boxes(boxes_by_frame, gt):
    """{frame: [(item_id, box)]} -> {item_id: gt id or -1} via per-frame Hungarian matching at IoU >= 0.3."""
    gbf = collections.defaultdict(list)
    for r in gt:
        gbf[int(r[0])].append(r)
    lab = {}
    for f, items in boxes_by_frame.items():
        g = np.array(gbf.get(f, []))
        for iid, _ in items:
            lab[iid] = -1
        if len(g) == 0:
            continue
        m = iou_matrix(np.array([b for _, b in items]), g[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= 0.3:
                lab[items[i][0]] = int(g[j, 1])
    return lab


if args.cmd == "build-det":
    index, labels = [], {}
    for cam in cams(args.scen):
        d = np.load(os.path.join(OUT, "alt", "dets", "yolo26x", f"{args.scen}_{cam}.npy"))
        roi = load_roi(args.scen, cam)
        H, W = roi.shape
        d = d[(d[:, 0] <= args.max_frame) & ((d[:, 0] - 1) % args.fps_sample == 0) & (d[:, 5] >= args.min_score) & (d[:, 4] >= args.min_h)]
        bx = np.clip((d[:, 1] + d[:, 3] / 2).astype(int), 0, W - 1)
        by = np.clip((d[:, 2] + d[:, 4]).astype(int), 0, H - 1)
        d = d[roi[by, bx]]
        by_f = collections.defaultdict(list)
        for k, r in enumerate(d):
            by_f[int(r[0])].append((k, r[1:5]))
        gt = load_gt(args.scen, cam)
        lab = label_boxes(by_f, gt[gt[:, 0] <= args.max_frame])
        odir = os.path.join(args.det_crops, args.scen, cam)
        os.makedirs(odir, exist_ok=True)
        for f, frame in iter_frames(video_path(args.scen, cam), 1, args.max_frame, step=args.fps_sample):
            for k, (x, y, w, h) in by_f.get(f, []):
                x0, y0 = int(max(0, x - 0.05 * w)), int(max(0, y - 0.05 * h))
                x1, y1 = int(min(W, x + 1.05 * w)), int(min(H, y + 1.05 * h))
                crop = frame[y0:y1, x0:x1]
                s = 320 / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
                fn = f"{cam}_{k}_{f}.jpg"
                cv2.imwrite(os.path.join(odir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                index.append(dict(scen=args.scen, cam=cam, tid=k, frame=f, box=[float(v) for v in (x, y, w, h)],
                                  t=float(global_time(args.scen, cam, f)), path=os.path.join(args.scen, cam, fn), tr_first=f, tr_last=f))
                labels[f"{cam}_{k}"] = lab.get(k, -1)
        print(cam, len(d), "detections", flush=True)
    json.dump(index, open(os.path.join(args.det_crops, f"index_{args.scen}.json"), "w"))
    json.dump(labels, open(os.path.join(args.det_crops, f"labels_{args.scen}.json"), "w"))
    print(f"E2 gallery: {len(index)} detections, {sum(v >= 0 for v in labels.values())} labelled")
    sys.exit()

# ── eval ──
src = open(os.path.join(ROOT, "exp5c_mtmc_cluster.py")).read()
sys.argv = ["exp5c", "--test", args.scen]
ns = {"__name__": "exp5c"}
exec(src[: src.index("priors = {s:")], ns)  # reuse cluster() and learn_time_prior wiring
prior = ns["learn_time_prior"](ns["TRAIN_FOR"][args.scen])


def items(crops, model, labels, max_frame=None):
    index = json.load(open(os.path.join(crops, f"index_{args.scen}.json")))
    E = np.load(os.path.join(crops, "emb", f"{model}_{args.scen}.npy"))
    g = collections.defaultdict(list)
    for i, r in enumerate(index):
        if max_frame is None or r["frame"] <= max_frame:
            g[(r["cam"], r["tid"])].append(i)
    out = []
    for (cam, tid), idx in g.items():
        area = np.array([index[i]["box"][2] * index[i]["box"][3] for i in idx])
        r0 = index[idx[0]]
        out.append(dict(cam=cam, tid=tid, gid=(tid if labels is None else labels.get(f"{cam}_{tid}", -1)),
                        q=E[idx[int(np.argmax(area))]], emb=l2n((E[idx] * (area / area.sum())[:, None]).sum(0)),
                        t0=float(global_time(args.scen, cam, r0["tr_first"])),
                        t1=float(global_time(args.scen, cam, min(r0["tr_last"], max_frame or 10**9)))))
    return out


def gallery_for(G, qcam):
    """Items usable for a query from camera qcam. Tracklets/detections of the query camera are dropped; a cluster
    keeps only its members from other cameras (its embedding is recomputed without them), so a cluster cannot win
    just because it contains the query's own tracklet."""
    out = []
    for g in G:
        if "members" not in g:
            if g["cam"] != qcam:
                out.append(g)
            continue
        mem = [m for m in g["members"] if m["cam"] != qcam]
        if mem:
            out.append(dict(gid=g["gid"], cam=mem[0]["cam"], cams={m["cam"] for m in mem}, emb=l2n(np.mean([m["emb"] for m in mem], 0)),
                            t0=min(m["t0"] for m in mem), t1=max(m["t1"] for m in mem)))
    return out


def evaluate(Q, G, name, confirm=False):
    r1, p10, camr10, camr50, lat, n = [], [], [], [], [], 0
    by_cam = collections.defaultdict(list)
    for q in Q:
        by_cam[q["cam"]].append(q)
    for qcam, qs in by_cam.items():
        Gc = gallery_for(G, qcam)
        Gm = np.stack([g["emb"] for g in Gc])
        gid = np.array([g["gid"] for g in Gc])
        gcams = [g.get("cams", {g["cam"]}) for g in Gc]
        t = time.time()
        S = np.stack([q["q"] for q in qs]) @ Gm.T
        lat.append((time.time() - t) / len(qs) * 1e3)
        for i, q in enumerate(qs):
            pos = gid == q["gid"]
            true_cams = set().union(*[gcams[j] for j in np.where(pos)[0]]) if pos.any() else set()
            if not true_cams:
                continue
            n += 1
            score = S[i].copy()
            if confirm:  # the user confirms the best-ranked correct sighting; the rest is re-ranked by the time prior
                order0 = np.argsort(-score)
                a = order0[np.argmax(pos[order0])]
                score -= 10.0 * ~np.array([j == a or time_ok(Gc[a], Gc[j], prior, "pair") for j in range(len(Gc))])
            order = np.argsort(-score)
            hits = pos[order]
            r1.append(hits[0])
            p10.append(hits[:10].mean())
            for K, acc in ((10, camr10), (50, camr50)):
                found = set().union(*[gcams[j] for j in order[:K][hits[:K]]]) if hits[:K].any() else set()
                acc.append(len(found & true_cams) / len(true_cams))
    return dict(arch=name, queries=n, gallery_items=len(G), R1=float(np.mean(r1)), P10=float(np.mean(p10)),
                cam_recall10=float(np.mean(camr10)), cam_recall50=float(np.mean(camr50)), query_ms=float(np.mean(lat)))


def evaluate_hybrid(Q, E1, clusters, mode):
    """E1 ranking, but the members of one tracklet's cluster are inserted right after it: the top-1 tracklet
    ('auto', no user) or the first correct tracklet the user confirms ('confirmed')."""
    cl_of = {i: c for c in clusters for i in c}
    r1, p10, camr10, camr50, n = [], [], [], [], 0
    G = np.stack([g["emb"] for g in E1])
    gid = np.array([g["gid"] for g in E1])
    gcam = np.array([g["cam"] for g in E1])
    for q in Q:
        valid = np.where(gcam != q["cam"])[0]
        pos_all = gid[valid] == q["gid"]
        true_cams = set(gcam[valid][pos_all])
        if not true_cams:
            continue
        n += 1
        order = list(valid[np.argsort(-(G[valid] @ q["q"]))])
        if mode == "auto":
            a = order[0]
        else:
            hits0 = [gid[j] == q["gid"] for j in order]
            a = order[hits0.index(True)]
        pos = order.index(a)
        mates = [j for j in cl_of.get(a, []) if j != a and gcam[j] != q["cam"]]
        mates.sort(key=lambda j: -float(G[j] @ q["q"]))
        rest = [j for j in order[pos + 1:] if j not in set(mates)]
        order = order[:pos + 1] + mates + rest
        hits = np.array([gid[j] == q["gid"] for j in order])
        r1.append(hits[0])
        p10.append(hits[:10].mean())
        for K, acc in ((10, camr10), (50, camr50)):
            acc.append(len({gcam[j] for j, h in zip(order[:K], hits[:K]) if h} & true_cams) / len(true_cams))
    return dict(arch=f"E1 + cluster expansion ({mode})", queries=n, gallery_items=len(E1), R1=float(np.mean(r1)),
                P10=float(np.mean(p10)), cam_recall10=float(np.mean(camr10)), cam_recall50=float(np.mean(camr50)), query_ms=None)


res = []
for model in args.models:
    Q = items(os.path.join(ROOT, "cache", "crops_gt"), model, None, args.max_frame)
    trk_labels = json.load(open(os.path.join(args.trk_labels, f"labels_{args.scen}.json")))
    E1 = items(args.trk_crops, model, trk_labels)
    E2 = items(args.det_crops, model, json.load(open(os.path.join(args.det_crops, f"labels_{args.scen}.json"))))
    tau = json.load(open(os.path.join(OUT, f"exp5c_mtmc_{model}_S02_S05.json")))["appearance+camera_pair_time"]["tau"]
    T = [dict(cam=t["cam"], tid=t["tid"], emb=t["emb"], t0=t["t0"], t1=t["t1"]) for t in E1]
    clusters = ns["cluster"](T, tau, prior, "pair")
    member = {i for m in clusters for i in m}
    E3 = []
    for m in clusters:
        votes = collections.Counter(E1[i]["gid"] for i in m if E1[i]["gid"] >= 0)
        E3.append(dict(gid=votes.most_common(1)[0][0] if votes else -1, members=[E1[i] for i in m]))
    E3 += [E1[i] for i in range(len(E1)) if i not in member]
    runs = [("E1 tracklets", E1, False), ("E1 tracklets + user confirm/time re-rank", E1, True),
            ("E2 detections @1fps", E2, False), ("E3 clusters (+singletons)", E3, False), ("hybrid auto", None, "auto"),
            ("hybrid confirmed", None, "confirmed")]
    for name, G, conf in runs:
        r = evaluate_hybrid(Q, E1, clusters, conf) if G is None else evaluate(Q, G, name, conf)
        r["model"] = model
        res.append(r)
        print(f"{model:16} {r['arch']:42} items {r['gallery_items']:6d} | R1 {r['R1']:.3f} P@10 {r['P10']:.3f} "
              f"camR@10 {r['cam_recall10']:.3f} camR@50 {r['cam_recall50']:.3f} | {r['query_ms'] or 0:.2f} ms/query", flush=True)
save_json(res, f"alt5_e2e_{args.scen}_{args.max_frame}.json")
