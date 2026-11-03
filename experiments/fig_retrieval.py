"""Figure: image-query retrieval examples on S05 GT tracklets (query photo + top-5 sightings from other cameras)."""
import argparse
import collections
import json
import os

import cv2
import numpy as np

from common import OUT, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="clipreid_pt_c05")
ap.add_argument("--scen", default="S05")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--seed", type=int, default=3)
args = ap.parse_args()
crops = os.path.join(ROOT, "cache", "crops_gt")
idx = json.load(open(os.path.join(crops, f"index_{args.scen}.json")))
E = np.load(os.path.join(crops, "emb", f"{args.model}_{args.scen}.npy"))
groups = collections.defaultdict(list)
for i, r in enumerate(idx):
    groups[(r["cam"], r["tid"])].append(i)
keys = list(groups)
area = lambda i: idx[i]["box"][2] * idx[i]["box"][3]  # noqa: E731
q_i = {k: max(groups[k], key=area) for k in keys}
G = np.stack([E[groups[k]].mean(0) for k in keys])
G /= np.linalg.norm(G, axis=1, keepdims=True)


def tile(i, label, color):
    im = cv2.resize(cv2.imread(os.path.join(crops, idx[i]["path"])), (180, 135))
    cv2.rectangle(im, (0, 0), (179, 134), color, 5)
    cv2.putText(im, label, (6, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(im, label, (6, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return im


rng = np.random.default_rng(args.seed)
rows = []
for qk in rng.choice(len(keys), args.n, replace=False):
    cam, tid = keys[qk]
    s = G @ E[q_i[keys[qk]]]
    order = [j for j in np.argsort(-s) if keys[j][0] != cam][:5]
    row = [tile(q_i[keys[qk]], f"QUERY {cam} id{tid}", (255, 255, 255))]
    for j in order:
        ok = keys[j][1] == tid
        row.append(tile(groups[keys[j]][len(groups[keys[j]]) // 2], f"{keys[j][0]} s={s[j]:.2f}", (0, 200, 0) if ok else (0, 0, 230)))
    rows.append(np.hstack(row))
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
out = os.path.join(OUT, "figures", f"retrieval_{args.model}_{args.scen}.jpg")
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out)
