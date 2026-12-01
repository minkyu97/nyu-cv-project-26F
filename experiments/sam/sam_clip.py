"""Tests 1 and 2: text-prompted SAM3 or SAM3.1 tracking of one camera clip, evaluated against the CityFlowV2 GT.

Writes results/sam_clip_<name>.json (timings, propagation fps, peak VRAM and RAM, VRAM after each frame, GT metrics for the
requested frame ranges with largest-component boxes and with SAM's own boxes) and the tracks to cache/tracks/<name>.npy
(rows [frame, id, x, y, w, h, prob]).

  .venv/bin/python sam_clip.py --version sam3.1 --max-obj 32 --batch 2 --scen S02 --cam c009 --start 1 --length 300 --ranges 1-90 1-300
  .venv/bin/python sam_clip.py --version sam3 --scen S02 --cam c009 --length 90 --ranges 1-90
"""
import argparse
import os

import numpy as np

from common import CACHE, Timer, eval_tracks_vs_gt, gpu_guard, load_gt, peak_rss_gib, save_json, video_path
from sam_utils import build_sam, frame_folder, track_text

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--version", default="sam3.1", choices=["sam3.1", "sam3"])
ap.add_argument("--max-obj", type=int, default=32, help="SAM3.1 max_num_objects")
ap.add_argument("--batch", type=int, default=2, help="SAM3.1 batched_grounding_batch_size")
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
ap.add_argument("--length", type=int, default=300)
ap.add_argument("--prompt", default="car")
ap.add_argument("--ranges", nargs="*", default=None, help="frame ranges to evaluate, e.g. 1-90 1-300 (default: the whole clip)")
ap.add_argument("--name", default=None, help="output name (default from the settings)")
ap.add_argument("--gpu-fraction", type=float, default=0.85)
args = ap.parse_args()
gpu_guard(args.gpu_fraction)

cfg = f"obj{args.max_obj}_b{args.batch}" if args.version == "sam3.1" else "default"
name = args.name or f"{args.version}_{cfg}_{args.scen}_{args.cam}_{args.start}_{args.length}"
end = args.start + args.length - 1
folder, n, _ = frame_folder(video_path(args.scen, args.cam), args.start, args.length, f"{args.scen}_{args.cam}")
with Timer() as t_build:
    predictor = build_sam(args.version, args.max_obj, args.batch)
rows, raw, stats = track_text(predictor, folder, args.start, args.prompt)

os.makedirs(os.path.join(CACHE, "tracks"), exist_ok=True)
np.save(os.path.join(CACHE, "tracks", name + ".npy"), rows)
res = dict(name=name, version=args.version, max_obj=args.max_obj if args.version == "sam3.1" else None,
           batch=args.batch if args.version == "sam3.1" else None, scen=args.scen, cam=args.cam, start=args.start, end=end,
           prompt=args.prompt, build_s=t_build.dt, **stats, peak_rss_gib=peak_rss_gib(),
           ids=int(len(np.unique(rows[:, 1]))) if len(rows) else 0, boxes=int(len(rows)), eval={})
gt = load_gt(args.scen, args.cam)
for rg in args.ranges or [f"{args.start}-{end}"]:
    lo, hi = (int(v) for v in rg.split("-"))
    res["eval"][rg] = dict(largest_component_box=eval_tracks_vs_gt(rows[:, :6], gt, frames=(lo, hi)),
                           sam_box=eval_tracks_vs_gt(raw[:, :6], gt, frames=(lo, hi)))
    e = res["eval"][rg]["largest_component_box"]
    print(f"{rg}: recall {e['recall']:.3f} IDF1 {e['idf1']:.3f} (SAM boxes: recall {res['eval'][rg]['sam_box']['recall']:.3f})")
print(f"{name}: {stats['fps']:.2f} fps, peak VRAM {stats['peak_vram_alloc_gib']:.1f} GiB, {res['ids']} ids")
print("saved", save_json(res, f"sam_clip_{name}.json"))
