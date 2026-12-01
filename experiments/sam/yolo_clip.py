"""Tests 1 and 2, reference: YOLO26x (640) + ByteTrack on the same camera clip as the SAM runs, evaluated against the GT.

Writes results/yolo_clip_<name>.json (fps over all frames and after a 30-frame warm-up, decoding and tracking included;
GT metrics for the requested frame ranges) and the tracks to cache/tracks/<name>.npy (rows [frame, id, x, y, w, h, score, cls]).

  .venv/bin/python yolo_clip.py --scen S02 --cam c009 --start 1 --end 1110 --ranges 1-90 1-300 1-1110
"""
import argparse
import os

import numpy as np

from common import CACHE, eval_tracks_vs_gt, gpu_guard, load_gt, save_json, video_path
from tracklets import load_yolo, yolo_track

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--end", type=int, default=1110)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--ranges", nargs="*", default=None)
args = ap.parse_args()
gpu_guard(0.6)

import torch  # noqa: E402

name = f"yolo26x_{args.imgsz}_bytetrack_{args.scen}_{args.cam}_{args.start}_{args.end}"
torch.cuda.reset_peak_memory_stats()
rows, stats = yolo_track(load_yolo(), video_path(args.scen, args.cam), args.start, args.end, imgsz=args.imgsz)
os.makedirs(os.path.join(CACHE, "tracks"), exist_ok=True)
np.save(os.path.join(CACHE, "tracks", name + ".npy"), rows)
res = dict(name=name, scen=args.scen, cam=args.cam, start=args.start, end=args.end, imgsz=args.imgsz, **stats,
           peak_vram_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, ids=int(len(np.unique(rows[:, 1]))), eval={})
gt = load_gt(args.scen, args.cam)
for rg in args.ranges or [f"{args.start}-{args.end}"]:
    lo, hi = (int(v) for v in rg.split("-"))
    res["eval"][rg] = eval_tracks_vs_gt(rows[:, :6], gt, frames=(lo, hi))
    print(f"{rg}: recall {res['eval'][rg]['recall']:.3f} IDF1 {res['eval'][rg]['idf1']:.3f}")
print(f"{name}: {stats['fps_after_warmup']:.1f} fps after warm-up")
print("saved", save_json(res, f"yolo_clip_{name}.json"))
