"""Exp 4a: extract vehicle crops for Re-ID from GT tracklets (or from predicted tracklets for exp5).

For every (camera, track id) tracklet, sample up to K frames evenly over its lifetime and save crops
(max side 320 px) plus an index with box, frame and synchronized time. CPU only; streams the video once.
"""
import argparse
import json
import os

import cv2
import numpy as np

from common import ROOT, cams, global_time, iter_frames, load_gt, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--k", type=int, default=10, help="crops per tracklet")
ap.add_argument("--source", default="gt", help="'gt' or a directory of predicted tracks <scen>_<cam>.npy")
ap.add_argument("--min-len", type=int, default=5, help="skip predicted tracklets shorter than this")
ap.add_argument("--min-h", type=float, default=0, help="skip predicted tracklets whose median box height is below this")
ap.add_argument("--out", default=os.path.join(ROOT, "cache", "crops_gt"))
args = ap.parse_args()

PAD = 0.05  # small context padding around the box
MAX_SIDE = 320


def sample_rows(rows, k):
    if len(rows) <= k:
        return rows
    idx = np.linspace(0, len(rows) - 1, k).round().astype(int)
    return rows[idx]


for scen in args.scen:
    index = []
    for cam in cams(scen):
        if args.source == "gt":
            tr = load_gt(scen, cam)
        else:
            p = os.path.join(args.source, f"{scen}_{cam}.npy")
            if not os.path.exists(p):
                continue
            tr = np.load(p)[:, :6]
        want = {}  # frame -> list of (tid, box)
        tracklets = {}
        for tid in np.unique(tr[:, 1]):
            rows = tr[tr[:, 1] == tid]
            rows = rows[np.argsort(rows[:, 0])]
            if args.source != "gt" and (len(rows) < args.min_len or np.median(rows[:, 5]) < args.min_h):
                continue
            tracklets[int(tid)] = dict(first=int(rows[0, 0]), last=int(rows[-1, 0]), n=len(rows))
            for r in sample_rows(rows, args.k):
                want.setdefault(int(r[0]), []).append((int(tid), r[2:6]))
        if not want:
            continue
        odir = os.path.join(args.out, scen, cam)
        os.makedirs(odir, exist_ok=True)
        last = max(want)
        for f, frame in iter_frames(video_path(scen, cam), 1, last):
            if f not in want:
                continue
            H, W = frame.shape[:2]
            for tid, (x, y, w, h) in want[f]:
                x0, y0 = int(max(0, x - PAD * w)), int(max(0, y - PAD * h))
                x1, y1 = int(min(W, x + w * (1 + PAD))), int(min(H, y + h * (1 + PAD)))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                crop = frame[y0:y1, x0:x1]
                s = MAX_SIDE / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
                fn = f"{cam}_{tid}_{f}.jpg"
                cv2.imwrite(os.path.join(odir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                index.append(dict(scen=scen, cam=cam, tid=tid, frame=f, box=[float(v) for v in (x, y, w, h)],
                                  t=float(global_time(scen, cam, f)), path=os.path.join(scen, cam, fn),
                                  tr_first=tracklets[tid]["first"], tr_last=tracklets[tid]["last"], tr_n=tracklets[tid]["n"]))
        print(f"{scen} {cam}: {len(tracklets)} tracklets, {sum(len(v) for v in want.values())} crops", flush=True)
    with open(os.path.join(args.out, f"index_{scen}.json"), "w") as fh:
        json.dump(index, fh)
    print(f"{scen}: total crops {len(index)}", flush=True)
