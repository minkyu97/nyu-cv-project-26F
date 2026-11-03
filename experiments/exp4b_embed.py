"""Exp 4b: compute Re-ID embeddings for crops listed in an index (from exp4a) with several backbones.

Model names are documented in reid_models.py (generic: dinov2_*, clip_b16, siglip2_b, pe_core_b; vehicle-specific:
clipreid_pt_c05, clipreid_veri, siglip2_reid; fine-tuned: ft_<tag>).
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from common import ROOT, Timer, gpu_guard
from reid_models import build

ap = argparse.ArgumentParser()
ap.add_argument("--crops", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--models", nargs="+", default=["dinov2_s", "dinov2_b", "dinov2_b_gem", "clip_b16", "clipreid_veri", "siglip2_reid"])
ap.add_argument("--bs", type=int, default=64)
args = ap.parse_args()
gpu_guard(0.5)
dev = "cuda"

os.makedirs(os.path.join(args.crops, "emb"), exist_ok=True)
for name in args.models:
    fn = build(name, dev)
    for scen in args.scen:
        out = os.path.join(args.crops, "emb", f"{name}_{scen}.npy")
        if os.path.exists(out):
            continue
        index = json.load(open(os.path.join(args.crops, f"index_{scen}.json")))
        embs = []
        load = lambda r: Image.open(os.path.join(args.crops, r["path"])).convert("RGB")  # noqa: E731
        with Timer() as t, ThreadPoolExecutor(8) as pool:
            for i in range(0, len(index), args.bs):
                embs.append(fn(list(pool.map(load, index[i:i + args.bs]))))
        E = np.concatenate(embs).astype(np.float32)
        np.save(out, E)
        print(f"{name} {scen}: {E.shape} in {t.dt:.1f}s ({len(index) / t.dt:.0f} img/s)", flush=True)
    del fn
    torch.cuda.empty_cache()
