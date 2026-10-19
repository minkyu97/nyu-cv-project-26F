"""Exp 3: stitch SAM3.1 chunk results (300-frame chunks with overlap) into whole-video tracks.

Chunks k and k+1 overlap by O frames. Local ids are linked by Hungarian matching on the mean IoU of their
boxes over the overlap frames; each output frame is taken from the chunk whose core region contains it.
Compares naive chunking (new ids every chunk), IoU stitching, and YOLO+ByteTrack on the whole video.
"""
import argparse
import glob
import os
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT, eval_tracks_vs_gt, iou_matrix, load_gt, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--prefix", default="exp1_sam3.1")
ap.add_argument("--suffix", default="_car_chunk")
ap.add_argument("--min-iou", type=float, default=0.5)
ap.add_argument("--bytetrack", default=os.path.join(OUT, "exp2_tracks", "yolo26x_1280_bytetrack"))
args = ap.parse_args()

files = glob.glob(os.path.join(OUT, f"{args.prefix}_{args.scen}_{args.cam}_*_*{args.suffix}.npy"))
chunks = []
for f in files:
    m = re.search(rf"{args.cam}_(\d+)_(\d+){args.suffix}\.npy$", f)
    chunks.append((int(m.group(1)), int(m.group(2)), np.load(f)))
chunks.sort(key=lambda c: c[0])
assert chunks, "no chunk files found"
print("chunks:", [(s, l, len(a)) for s, l, a in chunks])


def link(prev, cur, lo, hi):
    """Map cur local ids -> prev local ids using mean IoU over overlap frames [lo, hi]."""
    pa = prev[(prev[:, 0] >= lo) & (prev[:, 0] <= hi)]
    pb = cur[(cur[:, 0] >= lo) & (cur[:, 0] <= hi)]
    ia, ib = np.unique(pa[:, 1]), np.unique(pb[:, 1])
    if len(ia) == 0 or len(ib) == 0:
        return {}
    s = np.zeros((len(ia), len(ib)))
    c = np.zeros((len(ia), len(ib)))
    for f in range(lo, hi + 1):
        fa, fb = pa[pa[:, 0] == f], pb[pb[:, 0] == f]
        if len(fa) == 0 or len(fb) == 0:
            continue
        m = iou_matrix(fa[:, 2:6], fb[:, 2:6])
        ra = np.searchsorted(ia, fa[:, 1])
        rb = np.searchsorted(ib, fb[:, 1])
        s[np.ix_(ra, rb)] += m
        c[np.ix_(ra, rb)] += 1
    mean = np.where(c >= max(3, (hi - lo + 1) // 4), s / np.maximum(c, 1), 0)
    r, k = linear_sum_assignment(-mean)
    return {int(ib[j]): int(ia[i]) for i, j in zip(r, k) if mean[i, j] >= args.min_iou}


def assemble(stitch):
    out, next_gid, prev_map = [], 0, {}
    for k, (start, length, arr) in enumerate(chunks):
        end = start + length - 1
        lo = start if k == 0 else (chunks[k - 1][0] + chunks[k - 1][1] + start) // 2  # middle of overlap
        hi = end if k == len(chunks) - 1 else (end + chunks[k + 1][0]) // 2 - 1
        links = link(chunks[k - 1][2], arr, start, chunks[k - 1][0] + chunks[k - 1][1] - 1) if (stitch and k) else {}
        cur_map = {}
        for lid in np.unique(arr[:, 1]).astype(int):
            if lid in links and links[lid] in prev_map:
                cur_map[lid] = prev_map[links[lid]]
            else:
                cur_map[lid] = next_gid
                next_gid += 1
        sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] <= hi)].copy()
        sel[:, 1] = [cur_map[int(i)] for i in sel[:, 1]]
        out.append(sel)
        prev_map = cur_map
    return np.concatenate(out)


gt = load_gt(args.scen, args.cam)
span = (chunks[0][0], chunks[-1][0] + chunks[-1][1] - 1)
res = {}
for name, stitch in (("sam3.1_chunks_naive", False), ("sam3.1_chunks_iou_stitch", True)):
    pred = assemble(stitch)
    res[name] = eval_tracks_vs_gt(pred[:, :6], gt, frames=span)
    res[name]["n_ids"] = int(len(np.unique(pred[:, 1])))
bt = os.path.join(args.bytetrack, f"{args.scen}_{args.cam}.npy")
if os.path.exists(bt):
    p = np.load(bt)
    res["yolo26x_bytetrack_full_video"] = eval_tracks_vs_gt(p[:, :6], gt, frames=span)
    res["yolo26x_bytetrack_full_video"]["n_ids"] = int(len(np.unique(p[:, 1])))
for k, v in res.items():
    print(f"{k:32} IDF1 {v['idf1']:.3f} IDP {v['idp']:.3f} IDR {v['idr']:.3f} recall {v['recall']:.3f} "
          f"IDsw {v['num_switches']:.0f} ids/GT-track {v['pred_ids_per_gt_track']:.2f} dom-cov {v['dominant_id_coverage']:.3f} "
          f"n_ids {v['n_ids']}")
save_json(res, f"exp3_stitch_{args.scen}_{args.cam}.json")
