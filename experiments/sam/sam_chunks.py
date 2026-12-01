"""Test 2: SAM3.1 on a long camera video in overlapping chunks, with chunk tracks stitched by IoU over the overlaps.

Every chunk runs in its own process (sam_clip.py), so GPU memory is released between chunks and stays bounded whatever
the video length. Afterwards the chunk tracks are joined in two ways and evaluated against the GT, together with the
YOLO26x + ByteTrack tracks of the same frames (yolo_clip.py, run beforehand):
  naive   every chunk keeps its own ids (each id is cut at the middle of the overlap)
  stitch  ids of consecutive chunks are linked by Hungarian matching on the mean IoU over the overlap (>= --min-iou)

  .venv/bin/python sam_chunks.py --scen S02 --cam c009 --frames 1110 --chunk 300 --overlap 30
  .venv/bin/python sam_chunks.py --scen S02 --cam c009 --frames 1110 --stitch-only     # re-evaluate existing chunks
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import CACHE, OUT, ROOT, eval_tracks_vs_gt, iou_matrix, load_gt, save_json

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--frames", type=int, default=1110, help="process frames 1..N")
ap.add_argument("--chunk", type=int, default=300)
ap.add_argument("--overlap", type=int, default=30)
ap.add_argument("--max-obj", type=int, default=32)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--min-iou", type=float, default=0.5)
ap.add_argument("--yolo", default=None, help="YOLO tracks .npy (default: cache/tracks/yolo26x_640_bytetrack_<scen>_<cam>_1_<frames>.npy)")
ap.add_argument("--stitch-only", action="store_true")
args = ap.parse_args()

starts = []
s = 1
while s <= args.frames:
    starts.append((s, min(args.chunk, args.frames - s + 1)))
    if s + args.chunk - 1 >= args.frames:
        break
    s += args.chunk - args.overlap

chunks, runs = [], []
for start, length in starts:
    name = f"chunk_obj{args.max_obj}_b{args.batch}_{args.scen}_{args.cam}_{start}_{length}"
    if not args.stitch_only:
        cmd = [sys.executable, os.path.join(ROOT, "sam_clip.py"), "--version", "sam3.1", "--max-obj", str(args.max_obj),
               "--batch", str(args.batch), "--scen", args.scen, "--cam", args.cam, "--start", str(start), "--length", str(length),
               "--name", name]
        print("running", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
    r = json.load(open(os.path.join(OUT, f"sam_clip_{name}.json")))
    runs.append({k: r[k] for k in ("start", "end", "fps", "build_s", "add_prompt_s", "propagate_s", "peak_vram_alloc_gib", "peak_rss_gib", "ids")})
    chunks.append((start, length, np.load(os.path.join(CACHE, "tracks", name + ".npy"))))


def link(prev, cur, lo, hi):
    """Map ids of the current chunk to ids of the previous chunk by mean IoU over the overlap frames [lo, hi]."""
    pa, pb = prev[(prev[:, 0] >= lo) & (prev[:, 0] <= hi)], cur[(cur[:, 0] >= lo) & (cur[:, 0] <= hi)]
    ia, ib = np.unique(pa[:, 1]), np.unique(pb[:, 1])
    if len(ia) == 0 or len(ib) == 0:
        return {}
    s, c = np.zeros((len(ia), len(ib))), np.zeros((len(ia), len(ib)))
    for f in range(lo, hi + 1):
        fa, fb = pa[pa[:, 0] == f], pb[pb[:, 0] == f]
        if len(fa) and len(fb):
            ra, rb = np.searchsorted(ia, fa[:, 1]), np.searchsorted(ib, fb[:, 1])
            s[np.ix_(ra, rb)] += iou_matrix(fa[:, 2:6], fb[:, 2:6])
            c[np.ix_(ra, rb)] += 1
    mean = np.where(c >= max(3, (hi - lo + 1) // 4), s / np.maximum(c, 1), 0)
    r, k = linear_sum_assignment(-mean)
    return {int(ib[j]): int(ia[i]) for i, j in zip(r, k) if mean[i, j] >= args.min_iou}


def assemble(stitch):
    out, next_gid, prev_map, links_made = [], 0, {}, 0
    for k, (start, length, arr) in enumerate(chunks):
        end = start + length - 1
        lo = start if k == 0 else (chunks[k - 1][0] + chunks[k - 1][1] + start) // 2  # middle of the overlap
        hi = end if k == len(chunks) - 1 else (end + 1 + chunks[k + 1][0]) // 2 - 1  # the frame before the next chunk's lo
        links = link(chunks[k - 1][2], arr, start, chunks[k - 1][0] + chunks[k - 1][1] - 1) if (stitch and k) else {}
        links_made += len(links)
        cur_map = {}
        for lid in np.unique(arr[:, 1]).astype(int):
            if lid in links and links[lid] in prev_map:
                cur_map[lid] = prev_map[links[lid]]
            else:
                cur_map[lid], next_gid = next_gid, next_gid + 1
        sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] <= hi)].copy()
        sel[:, 1] = [cur_map[int(i)] for i in sel[:, 1]]
        out.append(sel)
        prev_map = cur_map
    return np.concatenate(out), links_made


gt = load_gt(args.scen, args.cam)
span = (1, chunks[-1][0] + chunks[-1][1] - 1)
crossing = [int(g) for g in np.unique(gt[(gt[:, 0] <= span[1]), 1])
            if any(gt[gt[:, 1] == g, 0].min() < s0 <= gt[gt[:, 1] == g, 0].max() for s0, _, _ in chunks[1:])]
res = dict(scen=args.scen, cam=args.cam, frames=span, chunk=args.chunk, overlap=args.overlap, max_obj=args.max_obj, batch=args.batch,
           min_iou=args.min_iou, chunks=runs, gt_vehicles=int(len(np.unique(gt[gt[:, 0] <= span[1], 1]))),
           gt_vehicles_crossing_a_chunk_start=len(crossing), methods={})
for key, stitch in (("sam3.1_chunks_naive", False), ("sam3.1_chunks_iou_stitch", True)):
    pred, nl = assemble(stitch)
    res["methods"][key] = dict(**eval_tracks_vs_gt(pred[:, :6], gt, frames=span), ids=int(len(np.unique(pred[:, 1]))), links=nl)
ypath = args.yolo or os.path.join(CACHE, "tracks", f"yolo26x_640_bytetrack_{args.scen}_{args.cam}_1_{args.frames}.npy")
if os.path.exists(ypath):
    p = np.load(ypath)
    res["methods"]["yolo26x_bytetrack_whole_video"] = dict(**eval_tracks_vs_gt(p[:, :6], gt, frames=span), ids=int(len(np.unique(p[:, 1]))))
for k, v in res["methods"].items():
    print(f"{k:32} IDF1 {v['idf1']:.3f} IDP {v['idp']:.3f} IDR {v['idr']:.3f} recall {v['recall']:.3f} "
          f"ID switches {v['num_switches']:.0f} ids per GT track {v['pred_ids_per_gt_track']:.2f} ids {v['ids']}")
print("saved", save_json(res, f"sam_chunks_{args.scen}_{args.cam}_1_{span[1]}.json"))
