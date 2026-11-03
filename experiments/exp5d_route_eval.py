"""Exp 5d: route-level evaluation of the MTMC clusters (exp5c), i.e. "can we follow one vehicle across cameras?".

For every GT vehicle, take the predicted cluster that holds most of its labelled tracklets and compare the set of
cameras: route recall = |cams found correctly| / |cams the vehicle visited| (only cameras where the detector produced
a labelled tracklet count as visitable), route precision = |correct cams| / |cams in the cluster|.
Also reports the share of vehicles whose full route (>= 80% of cameras) is recovered with >= 80% precision, and
whether the predicted camera order (by synchronized time) matches the GT order.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

from common import OUT, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="siglip2_reid")
ap.add_argument("--scen", default="S05")
ap.add_argument("--max-frame", type=int, default=0, help="0 = all frames")
ap.add_argument("--mode", default="appearance+camera_pair_time")
cli = ap.parse_args()

# reuse exp5c's loading / clustering code without running its CLI
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp5c_mtmc_cluster.py")).read()
sys.argv = ["exp5c", "--model", cli.model, "--test", cli.scen] + (["--test-max-frame", str(cli.max_frame)] if cli.max_frame else [])
ns = {"__name__": "exp5c"}
exec(src[: src.index("priors = {s:")], ns)
res5c = json.load(open(os.path.join(OUT, f"exp5c_mtmc_{cli.model}_S02_{cli.scen}.json")))
tau = res5c[cli.mode]["tau"]
mode = {"appearance+camera_pair_time": "pair", "appearance+global_time": "global", "appearance_only": None}[cli.mode]
prior = ns["learn_time_prior"](ns["TRAIN_FOR"][cli.scen])
T = ns["load"](cli.scen)
clusters = ns["cluster"](T, tau, prior, mode)
labels = json.load(open(os.path.join(OUT, "exp2_tracks", "yolo26x_640_bytetrack_filtered", f"labels_{cli.scen}.json")))
gid = [labels.get(f"{t['cam']}_{t['tid']}", -1) for t in T]

visit = collections.defaultdict(dict)  # gt vehicle -> cam -> earliest time (from labelled detected tracklets)
for i, t in enumerate(T):
    if gid[i] >= 0:
        visit[gid[i]][t["cam"]] = min(visit[gid[i]].get(t["cam"], 1e9), t["t0"])
member_of = {i: c for c, m in enumerate(clusters) for i in m}
rec, prec, full, order_ok = [], [], 0, []
for v, cams_v in visit.items():
    if len(cams_v) < 2:
        continue
    votes = collections.Counter(member_of[i] for i in range(len(T)) if gid[i] == v and i in member_of)
    if not votes:
        rec.append(0.0)
        prec.append(0.0)
        continue
    c = votes.most_common(1)[0][0]
    cams_c = {T[i]["cam"]: T[i]["t0"] for i in clusters[c]}
    correct = {T[i]["cam"] for i in clusters[c] if gid[i] == v}
    r, p = len(correct) / len(cams_v), len(correct) / len(cams_c)
    rec.append(r)
    prec.append(p)
    full += r >= 0.8 and p >= 0.8
    if len(correct) >= 2:
        gt_order = sorted(correct, key=lambda k: cams_v[k])
        pr_order = sorted(correct, key=lambda k: cams_c[k])
        order_ok.append(gt_order == pr_order)
out = dict(model=cli.model, mode=cli.mode, tau=tau, vehicles=len(rec), route_recall=float(np.mean(rec)),
           route_precision=float(np.mean(prec)), full_route_rate=full / max(len(rec), 1),
           order_correct=float(np.mean(order_ok)) if order_ok else None,
           mean_cams_per_vehicle=float(np.mean([len(c) for c in visit.values() if len(c) >= 2])))
print(out)
save_json(out, f"exp5d_route_{cli.model}_{cli.scen}.json")
