"""Exp 5a: turn raw single-camera tracks (exp2) into a searchable tracklet gallery and label it against GT.

Filtering (what a deployed system would also do):
  - length >= --min-len frames
  - bottom-centre inside the camera ROI for >= half of the frames (ROI = annotated road area)
  - not static: parked cars dominate the raw tracks but never appear in the multi-camera GT
GT labelling (evaluation only): a tracklet gets the GT id it overlaps most (IoU >= 0.3) if it matches that id in >= 50%
of its frames that fall inside the GT tracklet's annotated span (GT only covers part of each visible track), else -1.
Also reports the detection/tracking upper bound: share of GT tracklets covered by at least one kept tracklet.
"""
import argparse
import collections
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT, cams, iou_matrix, load_gt, load_roi, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--tracks", default=os.path.join(OUT, "exp2_tracks", "yolo26x_640_bytetrack"))
ap.add_argument("--min-len", type=int, default=10)
ap.add_argument("--max-frame", type=int, default=None, help="evaluate only frames <= this (S05: first 2000)")
ap.add_argument("--out", default=None, help="output dir (default: <tracks>_filtered)")
ap.add_argument("--min-move", type=float, default=0.75, help="min centre displacement in units of median box height")
args = ap.parse_args()

summary = {}
for scen in args.scen:
    out_dir = args.out or (args.tracks + "_filtered")
    os.makedirs(out_dir, exist_ok=True)
    labels = {}
    stats = collections.Counter()
    covered_gt = set()
    all_gt = set()
    for cam in cams(scen):
        p = os.path.join(args.tracks, f"{scen}_{cam}.npy")
        if not os.path.exists(p):
            continue
        pred = np.load(p)
        if args.max_frame:
            pred = pred[pred[:, 0] <= args.max_frame]
        roi = load_roi(scen, cam)
        H, W = roi.shape
        gt = load_gt(scen, cam)
        if args.max_frame:
            gt = gt[gt[:, 0] <= args.max_frame]
        all_gt |= {(cam, int(i)) for i in np.unique(gt[:, 1])}
        keep = []
        for tid in np.unique(pred[:, 1]):
            t = pred[pred[:, 1] == tid]
            stats["raw"] += 1
            if len(t) < args.min_len:
                stats["short"] += 1
                continue
            bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
            by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
            if roi[by, bx].mean() < 0.5:
                stats["outside_roi"] += 1
                continue
            c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
            if np.linalg.norm(c.max(0) - c.min(0)) < args.min_move * np.median(t[:, 5]):
                stats["static"] += 1
                continue
            keep.append(t)
        stats["kept"] += len(keep)
        kept = np.concatenate(keep) if keep else np.zeros((0, pred.shape[1]))
        np.save(os.path.join(out_dir, f"{scen}_{cam}.npy"), kept)
        # per-frame Hungarian matching of kept boxes to GT boxes -> majority GT id per tracklet
        votes = collections.defaultdict(collections.Counter)
        gt_by_f = collections.defaultdict(list)
        for r in gt:
            gt_by_f[int(r[0])].append(r)
        for f in np.unique(kept[:, 0]).astype(int):
            pf = kept[kept[:, 0] == f]
            gf = np.array(gt_by_f.get(f, []))
            if len(gf) == 0:
                continue
            m = iou_matrix(pf[:, 2:6], gf[:, 2:6])
            r, k = linear_sum_assignment(-m)
            for i, j in zip(r, k):
                if m[i, j] >= 0.3:
                    votes[int(pf[i, 1])][int(gf[j, 1])] += 1
        span = {int(i): (gt[gt[:, 1] == i, 0].min(), gt[gt[:, 1] == i, 0].max()) for i in np.unique(gt[:, 1])}
        for tid in np.unique(kept[:, 1]).astype(int):
            gid, cnt = votes[tid].most_common(1)[0] if votes[tid] else (-1, 0)
            if gid >= 0:
                f = kept[kept[:, 1] == tid, 0]
                inside = int(((f >= span[gid][0]) & (f <= span[gid][1])).sum())
                gid = gid if cnt >= max(3, 0.5 * inside) else -1
            labels[f"{cam}_{tid}"] = gid
            if gid >= 0:
                covered_gt.add((cam, gid))
                stats["labelled_gt"] += 1
    json.dump(labels, open(os.path.join(out_dir, f"labels_{scen}.json"), "w"))
    s = dict(stats)
    s["gt_tracklets"] = len(all_gt)
    s["gt_tracklets_covered"] = len(covered_gt & all_gt)
    s["gt_coverage"] = len(covered_gt & all_gt) / max(len(all_gt), 1)
    summary[scen] = s
    print(scen, s, flush=True)
save_json(summary, f"exp5a_filter_map_{'_'.join(args.scen)}.json")
