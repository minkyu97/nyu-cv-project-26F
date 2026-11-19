"""Embed every crop of a crop folder (in index order) with the three models.

Writes cache/emb/<folder>/<model>_<scen>.npy (float16, rows = index entries) and results/embed_<folder>.json with the
embedding throughput of each model (images / s, embedding only, crops already decoded), used for the cost comparison.

The PyTorch models run in fp16; the ONNX model (siglip2_reid) is an fp32 graph. With --fp32 the PyTorch models run in fp32
as well and the outputs get the suffix _fp32 (cache/emb/<folder>_fp32/, results/embed_<folder>_fp32.json): the embeddings
for the precision check of evaluate.py, and the throughput of all three models at the same precision.

  .venv/bin/python embed.py --folder crops_gt crops_gt_seg --scen S02 S05
  .venv/bin/python embed.py --folder crops_gt --scen S02 S05 --fp32
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import embedders
from common import CACHE, gpu_guard, save_json

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--folder", nargs="+", default=["crops_gt", "crops_gt_seg"])
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--models", nargs="+", default=list(embedders.MODELS))
ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--fp32", action="store_true", help="run the PyTorch models in fp32 instead of fp16; outputs get the suffix _fp32")
args = ap.parse_args()
gpu_guard(0.8)

import torch  # noqa: E402

models = {m: embedders.build(m, fp16=not args.fp32) for m in args.models}
suffix = "_fp32" if args.fp32 else ""
for folder in args.folder:
    speed = {m: [0, 0.0] for m in args.models}
    for scen in args.scen:
        index = json.load(open(os.path.join(CACHE, folder, f"index_{scen}.json")))
        out = {m: [] for m in args.models}
        for i in range(0, len(index), args.chunk):
            crops = [cv2.imread(os.path.join(CACHE, folder, r["path"])) for r in index[i:i + args.chunk]]
            for m, fn in models.items():
                torch.cuda.synchronize()
                t = time.time()
                out[m].append(fn(crops).astype(np.float16))
                torch.cuda.synchronize()
                speed[m][0] += len(crops)
                speed[m][1] += time.time() - t
            print(f"{folder} {scen}: {min(i + args.chunk, len(index))}/{len(index)}", flush=True)
        os.makedirs(os.path.join(CACHE, "emb", folder + suffix), exist_ok=True)
        for m in args.models:
            np.save(os.path.join(CACHE, "emb", folder + suffix, f"{m}_{scen}.npy"), np.concatenate(out[m]))
    save_json(dict(folder=folder, scen=args.scen, images_per_s={m: round(n / t, 1) for m, (n, t) in speed.items()},
                   images={m: n for m, (n, _) in speed.items()}, gpu=torch.cuda.get_device_name()), f"embed_{folder}{suffix}.json")
    print(folder, {m: round(n / t, 1) for m, (n, t) in speed.items()}, flush=True)
