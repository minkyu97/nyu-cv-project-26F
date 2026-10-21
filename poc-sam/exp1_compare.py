"""Exp 1 summary: evaluate every saved clip prediction (SAM3 / SAM3.1 variants / YOLO+ByteTrack) on a common
frame range, so models that could only run on shorter clips are compared fairly."""
import argparse
import glob
import json
import os

import numpy as np

from common import OUT, eval_tracks_vs_gt, load_gt, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--ranges", nargs="+", default=["1-90", "1-300"])
args = ap.parse_args()

runs = {}
for js in sorted(glob.glob(os.path.join(OUT, f"exp1_*_{args.scen}_{args.cam}_*.json"))):
    if "_chunk" in js:
        continue
    meta = json.load(open(js))
    npy = js[:-5] + ".npy"
    if os.path.exists(npy):
        name = os.path.basename(js)[5:-5]
        runs[name] = (np.load(npy), meta)
for tag in sorted(glob.glob(os.path.join(OUT, "exp2_tracks", "*"))):
    p = os.path.join(tag, f"{args.scen}_{args.cam}.npy")
    if os.path.exists(p):
        runs[os.path.basename(tag)] = (np.load(p), {})

gt = load_gt(args.scen, args.cam)
res = {}
for rng in args.ranges:
    lo, hi = map(int, rng.split("-"))
    print(f"\n== frames {lo}-{hi} ({len(np.unique(gt[(gt[:, 0] >= lo) & (gt[:, 0] <= hi), 1]))} GT vehicles)")
    for name, (pred, meta) in runs.items():
        if meta and meta["start"] + meta["length"] - 1 < hi:
            continue  # clip shorter than the range
        e = eval_tracks_vs_gt(pred[:, :6], gt, frames=(lo, hi))
        e.update({k: meta.get(k) for k in ("fps", "peak_vram_alloc_gib", "peak_rss_gib")})
        res[f"{rng}/{name}"] = e
        fps = f"{meta['fps']:.2f}" if meta else "  - "
        vram = f"{meta['peak_vram_alloc_gib']:.1f}" if meta else " - "
        print(f"  {name:52} recall {e['recall']:.3f} IDF1 {e['idf1']:.3f} IDP {e['idp']:.3f} IDsw {e['num_switches']:3.0f} "
              f"MT {e['mostly_tracked']:3.0f}/{e['num_unique_objects']:.0f} | fps {fps} VRAM {vram} GiB")
save_json(res, f"exp1_compare_{args.scen}_{args.cam}.json")
