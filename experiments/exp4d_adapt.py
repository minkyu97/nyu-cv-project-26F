"""Exp 4d: light domain adaptation of a frozen backbone on the CityFlow *training* scenarios.

Learns a linear projection (D -> 256) on frozen crop embeddings of S01/S03/S04 GT tracklets with a supervised
contrastive loss (positives = same vehicle, sampled across cameras). Epoch is picked on S02 (validation, img->mean
mAP); projected embeddings for S02/S05 are written as model '<backbone>+lin' so exp4c evaluates them unchanged.
Note: S04 and S05 share cameras (different time window, different vehicles) - same as the official AIC split.
"""
import argparse
import collections
import json
import os

import numpy as np
import torch

from common import ROOT, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--crops", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--backbone", default="clip_b16")
ap.add_argument("--train", nargs="+", default=["S01", "S03", "S04"])
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--dim", type=int, default=256)
ap.add_argument("--epochs", type=int, default=40)
args = ap.parse_args()
torch.manual_seed(0)
np.random.seed(0)


def load(scen):
    idx = json.load(open(os.path.join(args.crops, f"index_{scen}.json")))
    E = np.load(os.path.join(args.crops, "emb", f"{args.backbone}_{scen}.npy"))
    return idx, E


X, y, c = [], [], []
for k, s in enumerate(args.train):
    idx, E = load(s)
    X.append(E)
    y += [k * 100000 + r["tid"] for r in idx]  # ids are only unique within a scenario
    c += [r["cam"] for r in idx]
X = torch.tensor(np.concatenate(X), dtype=torch.float32)
y = torch.tensor(y)
by_id = collections.defaultdict(list)
for i, v in enumerate(y.tolist()):
    by_id[v].append(i)
ids = [v for v, l in by_id.items() if len({c[i] for i in l}) >= 2]
print(f"train crops {len(X)}, ids {len(ids)}")

proj = torch.nn.Linear(X.shape[1], args.dim)
opt = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=1e-4)


def supcon(z, lab, tau=0.07):
    z = torch.nn.functional.normalize(z, dim=1)
    sim = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (lab[:, None] == lab[None]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def project(scen):
    idx, E = load(scen)
    with torch.no_grad():
        Z = torch.nn.functional.normalize(proj(torch.tensor(E)), dim=1).numpy()
    return Z


def val_map():
    """img->mean mAP on the validation scenario (reuses exp4c's protocol without running its CLI)."""
    Z = project(args.val)
    idx = json.load(open(os.path.join(args.crops, f"index_{args.val}.json")))
    groups = collections.defaultdict(list)
    for i, r in enumerate(idx):
        groups[(r["cam"], r["tid"])].append(i)
    keys = list(groups)
    q = np.stack([Z[max(groups[k], key=lambda i: idx[i]["box"][2] * idx[i]["box"][3])] for k in keys])
    g = np.stack([Z[groups[k]].mean(0) for k in keys])
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    S = q @ g.T
    aps = []
    for i, (cam, tid) in enumerate(keys):
        valid = np.array([k[0] != cam for k in keys])
        pos = np.array([k[1] == tid for k in keys])[valid]
        if not pos.any():
            continue
        hits = pos[np.argsort(-S[i][valid])]
        ranks = np.where(hits)[0] + 1
        aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
    return float(np.mean(aps))


best = (-1, None, -1)
hist = []
for ep in range(args.epochs):
    np.random.shuffle(ids)
    losses = []
    for b in range(0, len(ids) - 32, 32):  # 32 ids x 4 crops per batch
        sel = []
        for v in ids[b:b + 32]:
            sel += list(np.random.choice(by_id[v], 4, replace=len(by_id[v]) < 4))
        sel = torch.tensor(sel)
        loss = supcon(proj(X[sel]), y[sel])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    m = val_map()
    hist.append((ep, float(np.mean(losses)), m))
    if m > best[0]:
        best = (m, {k: v.clone() for k, v in proj.state_dict().items()}, ep)
print("epochs (ep, loss, val mAP):", [(e, round(l, 3), round(v, 3)) for e, l, v in hist[::5]], "best", best[2], round(best[0], 3))
proj.load_state_dict(best[1])
for s in (args.val, args.test):
    np.save(os.path.join(args.crops, "emb", f"{args.backbone}+lin_{s}.npy"), project(s))
save_json(dict(backbone=args.backbone, best_epoch=best[2], val_mAP=best[0], history=hist), f"exp4d_adapt_{args.backbone}.json")
