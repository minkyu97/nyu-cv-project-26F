"""Extract the candidate crops of every tracklet (Part 1: GT tracklets; Part 2: YOLO26x + ByteTrack tracklets).

For each (camera, tracklet), up to --pool crops are taken at evenly spaced frames over the tracklet. Each crop gets a 5 %
context margin and a longest side of at most 320 px and is saved as JPEG (quality 92).
The index records per crop: frame, box, box area, whether the box touches the image border (within 2 px, "truncated"),
and sharpness (variance of the Laplacian of the saved crop). For GT tracklets the query crop is added as well: the crop of
the largest box over all frames of the tracklet (a stand-in for a user photo).

  .venv/bin/python extract_crops.py --source gt --scen S02 S05
  .venv/bin/python extract_crops.py --source yolo --scen S05          # needs cache/yolo_tracklets/ (yolo_tracklets.py)
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from common import CACHE, cams, iter_frames, load_gt, save_json, video_path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--source", choices=["gt", "yolo"], default="gt")
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--pool", type=int, default=30, help="candidate crops per tracklet")
ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()

PAD, MAX_SIDE, MIN_SIDE, BORDER = 0.05, 320, 8, 2
OUT_DIR = os.path.join(CACHE, f"crops_{args.source}")


def evenly(rows, k):
    return rows if len(rows) <= k else rows[np.linspace(0, len(rows) - 1, k).round().astype(int)]


def load_tracklets(scen, cam):
    """-> {tid: (rows [frame, id, x, y, w, h] sorted by frame, GT id)}"""
    if args.source == "gt":
        g = load_gt(scen, cam)
        return {int(t): (g[g[:, 1] == t][np.argsort(g[g[:, 1] == t][:, 0])], int(t)) for t in np.unique(g[:, 1])}
    d = os.path.join(CACHE, "yolo_tracklets")
    rows = np.load(os.path.join(d, f"{scen}_{cam}.npy"))
    labels = {int(k): v for k, v in json.load(open(os.path.join(d, f"{scen}_{cam}_labels.json"))).items()}
    return {t: (rows[rows[:, 1] == t][:, :6], labels[t]) for t in labels}


def run_camera(job):
    scen, cam = job
    tracklets = load_tracklets(scen, cam)
    want = {}  # frame -> list of (tid, box, role)
    for tid, (rows, _) in tracklets.items():
        for r in evenly(rows, args.pool):
            want.setdefault(int(r[0]), []).append((tid, r[2:6], "pool"))
        if args.source == "gt":
            q = rows[int(np.argmax(rows[:, 4] * rows[:, 5]))]
            want.setdefault(int(q[0]), []).append((tid, q[2:6], "query"))
    odir = os.path.join(OUT_DIR, scen, cam)
    os.makedirs(odir, exist_ok=True)
    recs = []
    if want:
        for f, frame in iter_frames(video_path(scen, cam), min(want), max(want)):
            if f not in want:
                continue
            H, W = frame.shape[:2]
            for tid, (x, y, w, h), role in want[f]:
                x0, y0 = int(max(0, x - PAD * w)), int(max(0, y - PAD * h))
                x1, y1 = int(min(W, x + w * (1 + PAD))), int(min(H, y + h * (1 + PAD)))
                if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                    continue
                crop = frame[y0:y1, x0:x1]
                s = MAX_SIDE / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
                fn = f"{cam}_{tid}_{f}_{role[0]}.jpg"
                cv2.imwrite(os.path.join(odir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                recs.append(dict(scen=scen, cam=cam, tid=tid, gid=tracklets[tid][1], role=role, frame=f,
                                 box=[round(float(v), 1) for v in (x, y, w, h)], area=float(w * h),
                                 truncated=bool(x <= BORDER or y <= BORDER or x + w >= W - BORDER or y + h >= H - BORDER),
                                 sharpness=round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 2), path=os.path.join(scen, cam, fn),
                                 tr_first=int(tracklets[tid][0][0, 0]), tr_last=int(tracklets[tid][0][-1, 0]), tr_frames=int(len(tracklets[tid][0]))))
    return scen, cam, len(tracklets), recs


summary = {}
for scen in args.scen:
    with Pool(args.workers) as p:
        res = p.map(run_camera, [(scen, c) for c in cams(scen)])
    index = [r for _, _, _, recs in res for r in recs]
    with open(os.path.join(OUT_DIR, f"index_{scen}.json"), "w") as fh:
        json.dump(index, fh)
    pool = [r for r in index if r["role"] == "pool"]
    per = np.bincount(np.unique([(r["cam"], r["tid"]) for r in pool], axis=0, return_counts=True)[1])
    summary[scen] = dict(cameras=len(res), tracklets=int(sum(n for _, _, n, _ in res)),
                         tracklets_with_crops=int(len({(r["cam"], r["tid"]) for r in pool})),
                         pool_crops=len(pool), query_crops=sum(r["role"] == "query" for r in index),
                         crops_per_tracklet_median=float(np.median(np.unique([(r["cam"], r["tid"]) for r in pool], axis=0, return_counts=True)[1])),
                         tracklets_with_fewer_than_pool=int(per[:args.pool].sum()),
                         truncated_share=round(float(np.mean([r["truncated"] for r in pool])), 3),
                         gt_linked_share=round(float(np.mean([r["gid"] >= 0 for r in pool])), 3))
    print(scen, summary[scen], flush=True)
save_json(dict(source=args.source, pool=args.pool, pad=PAD, max_side=MAX_SIDE, summary=summary), f"crops_{args.source}_summary.json")
