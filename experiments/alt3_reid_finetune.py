"""Alt C3b: fine-tune a Re-ID backbone on the CityFlow *training* scenarios (GT crops of S01/S03/S04, 184 vehicles).

Standard strong-baseline recipe (BoT / CLIP-ReID stage-2 style), scaled down for a laptop:
  PK sampling (16 ids x 4 crops, crops spread over cameras), ID loss with label smoothing on a BN-neck + soft-margin
  batch-hard triplet loss, augmentation (resized crop, flip, colour jitter, random erasing), only the last N transformer
  blocks + output norm/projection trainable, bf16 autocast, cosine LR. The epoch is chosen on S02 (validation, image ->
  tracklet-mean mAP); the checkpoint is written to weights/ft_<tag>.pt and is then embedded like any other model (exp4b).
"""
import argparse
import collections
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2

from common import ROOT, gpu_guard, save_json
from reid_models import build_backbone

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="clipreid_pt_c05")
ap.add_argument("--tag", required=True)
ap.add_argument("--train", nargs="+", default=["S01", "S03", "S04"])
ap.add_argument("--val", default="S02")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--iters", type=int, default=120, help="iterations per epoch (~ one pass over the crops)")
ap.add_argument("--unfreeze", type=int, default=4, help="number of last transformer blocks to train")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--lr-head", type=float, default=1e-3)
ap.add_argument("--P", type=int, default=16)
ap.add_argument("--K", type=int, default=4)
args = ap.parse_args()
gpu_guard(0.8)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
CROPS = os.path.join(ROOT, "cache", "crops_gt")
dev = "cuda"

backbone, S, norm = build_backbone(args.base)
mean, std = torch.tensor(norm[0]).view(1, 3, 1, 1), torch.tensor(norm[1]).view(1, 3, 1, 1)


def load_split(scens, size):
    imgs, ids, camid = [], [], []
    for k, s in enumerate(scens):
        idx = json.load(open(os.path.join(CROPS, f"index_{s}.json")))
        with ThreadPoolExecutor(8) as pool:
            imgs += list(pool.map(lambda r: np.asarray(Image.open(os.path.join(CROPS, r["path"])).convert("RGB").resize((size, size), Image.BICUBIC)), idx))
        ids += [k * 100000 + r["tid"] for r in idx]
        camid += [f"{s}_{r['cam']}" for r in idx]
    return np.stack(imgs), ids, camid


t0 = time.time()
X, ids, camid = load_split(args.train, S + 16)  # slightly larger for random crops
uid = sorted(set(ids))
y = np.array([uid.index(i) for i in ids])
by_id = collections.defaultdict(list)
for i, v in enumerate(y):
    by_id[v].append(i)
pk_ids = [v for v, l in by_id.items() if len({camid[i] for i in l}) >= 2]
print(f"train: {len(X)} crops, {len(uid)} ids ({len(pk_ids)} multi-camera) loaded in {time.time() - t0:.0f}s", flush=True)

aug = v2.Compose([v2.RandomResizedCrop(S, scale=(0.7, 1.0), ratio=(0.8, 1.25), antialias=True), v2.RandomHorizontalFlip(),
                  v2.ColorJitter(0.25, 0.25, 0.2, 0.03)])
erase = v2.RandomErasing(p=0.5, scale=(0.02, 0.2), value=0)


def batch():
    sel = []
    for v in random.sample(pk_ids, args.P):
        pool = by_id[v]
        cams = collections.defaultdict(list)
        for i in pool:
            cams[camid[i]].append(i)
        order = [random.choice(c) for c in random.sample(list(cams.values()), len(cams))]  # one per camera first
        while len(order) < args.K:
            order.append(random.choice(pool))
        sel += order[: args.K]
    imgs = torch.from_numpy(X[sel]).permute(0, 3, 1, 2)
    imgs = torch.stack([erase((aug(im).float() / 255 - mean[0]) / std[0]) for im in imgs])
    return imgs, torch.tensor(y[sel])


# trainable part: last N blocks + output norm/projection; embeddings, early blocks and any text tower stay frozen
n_blocks = len(backbone.blocks)
frozen_blocks = {id(p) for b in list(backbone.blocks)[: n_blocks - args.unfreeze] for p in b.parameters()}
train_params = []
for name, p in backbone.named_parameters():
    early = any(k in name for k in ("embed", "conv1", "patch", "positional", "class_embedding", "ln_pre", "pre_layrnorm", "text"))
    p.requires_grad = id(p) not in frozen_blocks and not early
    if p.requires_grad:
        train_params.append(p)
backbone = backbone.to(dev)
with torch.no_grad():
    D = backbone(torch.zeros(2, 3, S, S, device=dev)).shape[1]
neck = torch.nn.BatchNorm1d(D).to(dev)
neck.bias.requires_grad_(False)
clf = torch.nn.Linear(D, len(uid), bias=False).to(dev)
opt = torch.optim.AdamW([{"params": train_params, "lr": args.lr}, {"params": list(neck.parameters()) + list(clf.parameters()), "lr": args.lr_head}],
                        weight_decay=1e-4)
total = args.epochs * args.iters
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.iters) * 0.5 * (1 + math.cos(math.pi * s / total)))
print(f"backbone {args.base}: {sum(p.numel() for p in train_params) / 1e6:.1f}M trainable / "
      f"{sum(p.numel() for p in backbone.parameters()) / 1e6:.1f}M, feature dim {D}", flush=True)


def triplet(f, lab):
    f = F.normalize(f, dim=1)
    d = torch.cdist(f, f)
    same = lab[:, None] == lab[None]
    ap_ = (d * same).max(1).values
    an = (d + 1e3 * same).min(1).values
    return F.softplus(ap_ - an).mean()


Xv, ids_v, cam_v = load_split([args.val], S)
idx_v = json.load(open(os.path.join(CROPS, f"index_{args.val}.json")))


@torch.inference_mode()
def embed_val():
    backbone.eval()
    out = []
    for i in range(0, len(Xv), 128):
        x = (torch.from_numpy(Xv[i:i + 128]).permute(0, 3, 1, 2).float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(F.normalize(backbone(x.to(dev)).float(), dim=1).cpu().numpy())
    backbone.train()
    return np.concatenate(out)


def val_map(E):
    """S02 image (largest crop) -> tracklet (mean) mAP over other cameras, as in exp4c 'img->mean'."""
    g = collections.defaultdict(list)
    for i, r in enumerate(idx_v):
        g[(r["cam"], r["tid"])].append(i)
    keys = list(g)
    Q = np.stack([E[max(g[k], key=lambda i: idx_v[i]["box"][2] * idx_v[i]["box"][3])] for k in keys])
    G = np.stack([E[g[k]].mean(0) for k in keys])
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    Sm = Q @ G.T
    cams = np.array([k[0] for k in keys])
    tids = np.array([k[1] for k in keys])
    aps = []
    for i, k in enumerate(keys):
        v = np.where(cams != k[0])[0]
        p = tids[v] == k[1]
        if p.any():
            r = np.where(p[np.argsort(-Sm[i, v])])[0] + 1
            aps.append(np.mean(np.arange(1, len(r) + 1) / r))
    return float(np.mean(aps))


hist = [dict(epoch=0, loss=None, val_mAP=val_map(embed_val()))]
print(f"epoch 0 (no training): S02 mAP {hist[0]['val_mAP']:.3f}", flush=True)
best = (hist[0]["val_mAP"], {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}, 0)
backbone.train()
for ep in range(1, args.epochs + 1):
    t0, losses = time.time(), []
    for _ in range(args.iters):
        x, lab = batch()
        x, lab = x.to(dev, non_blocking=True), lab.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = backbone(x).float()
            loss = F.cross_entropy(clf(neck(f)), lab, label_smoothing=0.1) + triplet(f, lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    m = val_map(embed_val())
    hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_mAP=m, sec=time.time() - t0))
    print(f"epoch {ep}: loss {np.mean(losses):.3f} S02 mAP {m:.3f} ({time.time() - t0:.0f}s, "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 1024**3:.1f} GiB)", flush=True)
    if m > best[0]:
        best = (m, {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}, ep)

os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
torch.save({"base": args.base, "state_dict": best[1], "epoch": best[2], "val_mAP": best[0]},
           os.path.join(ROOT, "weights", f"ft_{args.tag}.pt"))
save_json(dict(vars(args), best_epoch=best[2], best_val_mAP=best[0], history=hist), f"alt3_finetune_{args.tag}.json")
print(f"best epoch {best[2]} S02 mAP {best[0]:.3f} -> weights/ft_{args.tag}.pt")
