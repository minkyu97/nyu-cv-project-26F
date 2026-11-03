"""Architecture B (no tracker): detector on frames sampled at --sample-fps -> one Re-ID embedding per detection ->
image query search; hits from the same camera within --merge-s seconds are merged into one sighting for display.

Simplest possible pipeline (no tracking, no tracklet aggregation); the gallery is ~25x larger than A's and contains
every parked car once per sampled frame.
Example:
  .venv/bin/python arch_b_detection_search.py --scen S05 --cams c016 c017 c018 c020 c021 --max-frames 400 \\
      --query cache/crops_gt/S05/c019/c019_332_308.jpg --out results/arch_demo
"""
import argparse
import os
import time

import numpy as np

import arch_lib as L

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
L.add_common_args(ap)
g = ap.add_argument_group("architecture B")
g.add_argument("--detector", default="yolo26x", choices=sorted(L.DETECTORS))
g.add_argument("--imgsz", type=int, default=640)
g.add_argument("--sample-fps", type=float, default=1.0, help="detections are taken from frames at this rate")
g.add_argument("--min-score", type=float, default=0.4)
g.add_argument("--min-h", type=float, default=40, help="ignore detections smaller than this (px)")
g.add_argument("--merge-s", type=float, default=2.0, help="merge same-camera hits closer than this (s) in the output")
args = ap.parse_args()
embedder = L.setup(args)


def build_gallery():
    det = L.Detector(args.detector, args.imgsz)
    emb, meta, thumbs = [], [], []
    for cam in L.cameras_from_args(args):
        step = max(1, int(round(cam.fps / args.sample_fps)))
        crops, m = [], []
        for f, frame, d in L.detect_video(cam, det, args.max_frames, step=step):
            for x, y, w, h, s, c in d:
                if s < args.min_score or h < args.min_h:
                    continue
                if cam.roi is not None:
                    H, W = cam.roi.shape
                    if not cam.roi[min(int(y + h), H - 1), min(max(int(x + w / 2), 0), W - 1)]:
                        continue
                crops.append(L.crop(frame, (x, y, w, h)))
                m.append(dict(cam=cam.name, frame=f, t0=cam.time(f), t1=cam.time(f), box=[float(x), float(y), float(w), float(h)], det_score=float(s)))
        if crops:
            emb.append(L.embed_bgr(embedder, crops))
            meta += m
            thumbs += [L.thumb(c) for c in crops]
        print(f"{cam.name}: {len(crops)} detections", flush=True)
    return np.concatenate(emb), meta, thumbs


path = L.cache_path(args, "B", f"{args.detector}/{args.imgsz}/{args.sample_fps}/{args.min_score}/{args.min_h}")
if os.path.exists(path) and not args.rebuild:
    G, meta, thumbs = L.load_gallery(path)
else:
    t = time.time()
    G, meta, thumbs = build_gallery()
    L.save_gallery(path, G, meta, thumbs)
    print(f"gallery: {len(meta)} detections built in {time.time() - t:.0f}s -> {path}")
queries = L.load_queries(args.query)
q = L.l2n(L.embed_bgr(embedder, queries).mean(0))
ranked = L.search(q, G, meta, args.topk * 20, L.time_prior_for(args), args.confirm, args.rerank)
merged, last = [], {}
for j, s in ranked:  # one sighting per (camera, time window)
    c, t = meta[j]["cam"], meta[j]["t0"]
    if c in last and any(abs(t - u) <= args.merge_s for u in last[c]):
        continue
    last.setdefault(c, []).append(t)
    merged.append((j, s))
    if len(merged) == args.topk:
        break
L.write_outputs(args, "arch_b", queries, merged, meta, thumbs, dict(gallery_items=len(meta)))
