"""Why are the route candidates of the demo so short? Diagnostics for route-analysis.md.

Re-implements the cross-camera clustering of the index (arch_lib.cluster_tracklets) with switchable parts, checks that
the current configuration reproduces the stored clusters exactly, and measures each cause:

  * time prior: "pair" (current: ordered camera-pair range from training GT), "sym" (same ranges, either direction),
    "global" (global window only), "none"
  * appearance threshold tau
  * same-camera fragment stitching before clustering (tracker breaks)

Metrics (GT is used for evaluation only): cross-camera pairwise precision / recall of "same cluster" against "same GT
vehicle", per-vehicle camera coverage of its best cluster, and the route candidates a dataset query sees in the demo
(score >= threshold). Writes results/route_analysis_<index>.json and, with --vehicle, a per-pair dump of that vehicle.

  .venv/bin/python analyze_routes.py --index index/S05_1000 --vehicle 345
  .venv/bin/python analyze_routes.py --index index/S02_full            # validation scenario (tau)
"""
import argparse
import collections
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
from common import TRAIN_FOR, cams, global_time, load_gt, time_ok  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--index", required=True)
ap.add_argument("--vehicle", type=int, default=None, help="GT vehicle to dump pair by pair (e.g. 345)")
ap.add_argument("--threshold", type=float, default=core.NOT_FOUND_THRESHOLD)
ap.add_argument("--out", default=None)
args = ap.parse_args()

eng = core.Engine(args.index)  # stored routes (as indexed); loads the Re-ID model (dataset query embeddings)
meta, G, cfg = eng.meta, eng.G, eng.cfg
TAU = cfg["tau"]
cam = np.array([m["cam"] for m in meta])
gid = np.array([m["gt_id"] if m["gt_id"] is not None else -1 for m in meta])
prior = eng.prior
S = G @ G.T


# ── time checks ─────────────────────────────────────────────────────────────────────────────────────────────────
def time_check(mode):
    if mode == "none" or prior is None:
        return lambda a, b: True
    if mode == "global":
        return lambda a, b: time_ok(a, b, prior, "global")
    if mode == "pair":
        return lambda a, b: time_ok(a, b, prior, "pair")
    return lambda a, b: time_ok(a, b, prior, "either")  # "sym": the ordered-pair range, either direction of travel


# ── clustering (same algorithm as arch_lib.cluster_tracklets, pluggable time check) ──────────────────────────────
def cluster(Gm, mt, tau, ok):
    n = len(mt)
    Sm = Gm @ Gm.T
    cm = np.array([m["cam"] for m in mt])
    t0, t1 = np.array([m["t0"] for m in mt]), np.array([m["t1"] for m in mt])
    gap = np.maximum(0, np.maximum(t0[None] - t1[:, None], t0[:, None] - t1[None]))
    iu = np.argwhere(np.triu((Sm >= tau) & (cm[None] != cm[:, None]), 1))
    if len(iu):
        iu = iu[[ok(mt[i], mt[j]) for i, j in iu]]
    iu = iu[np.argsort(-Sm[iu[:, 0], iu[:, 1]], kind="stable")] if len(iu) else iu
    parent, members = list(range(n)), {i: [i] for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in iu:
        a, b = find(i), find(j)
        if a == b:
            continue
        A, B = members[a], members[b]
        if Sm[np.ix_(A, B)].mean() < tau or any(cm[p] == cm[q] and gap[p, q] == 0 for p in A for q in B):
            continue
        parent[b] = a
        members[a] = A + B
        del members[b]
    return [m for m in members.values() if len({cm[i] for i in m}) >= 2]


def stitch_groups(max_gap=1.5, max_dist=1.5, min_sim=0.5):
    """Same-camera fragments that continue each other (|time gap| <= max_gap s, end box of the earlier one within
    max_dist box heights of the start box of the later one, similarity >= min_sim) -> list of index groups."""
    parent = list(range(len(meta)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for c in set(cam):
        idx = sorted(np.where(cam == c)[0], key=lambda i: meta[i]["t0"])
        for i, j in itertools.combinations(idx, 2):
            a, b = (i, j) if meta[i]["t0"] <= meta[j]["t0"] else (j, i)
            if abs(meta[b]["t0"] - meta[a]["t1"]) > max_gap or meta[b]["t1"] <= meta[a]["t1"] or S[a, b] < min_sim:
                continue
            ra, rb = eng.track_rows[a], eng.track_rows[b]
            ea = ra[np.argmin(np.abs(ra[:, 0] - rb[0, 0]))]  # box of a nearest in time to b's first box
            ca, cb = ea[1:3] + ea[3:5] / 2, rb[0, 1:3] + rb[0, 3:5] / 2
            if np.linalg.norm(ca - cb) <= max_dist * max(ea[4], rb[0, 4]):
                parent[find(b)] = find(a)
    groups = collections.defaultdict(list)
    for i in range(len(meta)):
        groups[find(i)].append(i)
    return list(groups.values())


def run(tau=TAU, mode="pair", stitch=False):
    if not stitch:
        return cluster(G, meta, tau, time_check(mode))
    groups = stitch_groups()
    Ge = np.stack([core.L.l2n(G[g].mean(0)) for g in groups])
    me = [dict(cam=meta[g[0]]["cam"], t0=min(meta[i]["t0"] for i in g), t1=max(meta[i]["t1"] for i in g)) for g in groups]
    return [[i for e in c for i in groups[e]] for c in cluster(Ge, me, tau, time_check(mode))]


# ── metrics ─────────────────────────────────────────────────────────────────────────────────────────────────────
def metrics(clusters):
    lab = np.arange(len(meta)) * -1 - 1  # singletons: own label
    for k, c in enumerate(clusters):
        lab[c] = k
    diff = cam[:, None] != cam[None]
    same_pred = (lab[:, None] == lab[None]) & diff
    same_gt = (gid[:, None] == gid[None]) & (gid[:, None] >= 0) & diff
    iu = np.triu_indices(len(meta), 1)
    tp, pp, pos = (same_pred & same_gt)[iu].sum(), same_pred[iu].sum(), same_gt[iu].sum()
    cov, full, parts = [], [], []
    for v in np.unique(gid[gid >= 0]):
        mine = np.where(gid == v)[0]
        vc = set(cam[mine])
        if len(vc) < 2:
            continue
        by = collections.defaultdict(set)
        for i in mine:
            by[lab[i]].add(cam[i])
        best = max(len(s) for s in by.values())
        cov.append(best / len(vc))
        full.append(best == len(vc))
        parts.append(len(by))
    in_cl = sum(len(c) for c in clusters)
    P, R = tp / max(pp, 1), tp / max(pos, 1)
    return dict(clusters=len(clusters), sightings_in_clusters=int(in_cl), single_sightings=int(len(meta) - in_cl),
                pair_precision=round(float(P), 3), pair_recall=round(float(R), 3), pair_f1=round(float(2 * P * R / max(P + R, 1e-9)), 3),
                vehicles=len(cov), camera_coverage=round(float(np.mean(cov)), 3), fully_linked=round(float(np.mean(full)), 3),
                groups_per_vehicle=round(float(np.mean(parts)), 2))


queries = [(q, eng.embed(eng.query_crop(q))) for q in eng.dataset_queries()] if eng.has_gt else []


def demo_view(clusters, thr=args.threshold):
    """What dataset queries see in tab 2: route candidates (clusters + single sightings) scoring >= thr."""
    in_cl = {i for c in clusters for i in c}
    groups = clusters + [[i] for i in range(len(meta)) if i not in in_cl]
    n_list, n_single, cov1, r1 = [], [], [], []
    for q, e in queries:
        listed = []
        for g in groups:
            mem = [i for i in g if cam[i] != q["cam"]]
            if mem:
                s = float(core.L.l2n(G[mem].mean(0)) @ e)
                if s >= thr:
                    listed.append((s, mem))
        listed.sort(key=lambda x: -x[0])
        n_list.append(len(listed))
        n_single.append(sum(len(set(cam[m])) == 1 for _, m in listed))
        truth = set(q["cams"])
        first = next((m for _, m in listed if np.mean(gid[m] == q["gt_id"]) > 0.5), None)
        cov1.append(0.0 if first is None else len(set(cam[[i for i in first if gid[i] == q["gt_id"]]]) & truth) / len(truth))
        r1.append(bool(listed) and np.mean(gid[listed[0][1]] == q["gt_id"]) > 0.5)
    return dict(queries=len(queries), routes_listed=round(float(np.mean(n_list)), 2),
                single_camera_share=round(float(np.sum(n_single) / max(np.sum(n_list), 1)), 3),
                route1_correct=round(float(np.mean(r1)), 3), best_route_camera_recall=round(float(np.mean(cov1)), 3))


def oracle_routes(thr=args.threshold):
    """Score of a perfect route (all our sightings of the query vehicle outside the query camera) for each dataset
    query: would it even be listed (score >= thr)? Compared with the best single sighting of that vehicle."""
    sc, best = [], []
    for q, e in queries:
        mem = [i for i in np.where(gid == q["gt_id"])[0] if cam[i] != q["cam"]]
        if len({cam[i] for i in mem}) < 2:
            continue
        sc.append(float(core.L.l2n(G[mem].mean(0)) @ e))
        best.append(max(float(G[i] @ e) for i in mem))
    sc, best = np.array(sc), np.array(best)
    return dict(queries=len(sc), route_score_median=round(float(np.median(sc)), 3), listed_share=round(float(np.mean(sc >= thr)), 3),
                best_sighting_score_median=round(float(np.median(best)), 3), best_sighting_listed_share=round(float(np.mean(best >= thr)), 3))


# ── 0) the re-implementation reproduces the stored index ────────────────────────────────────────────────────────
base = run()
same = sorted(map(sorted, base)) == sorted(map(sorted, eng.clusters))
print(f"re-implementation reproduces the {len(eng.clusters)} stored clusters: {same}")
assert same, "clustering re-implementation differs from the index"
out = dict(index=args.index, scen=cfg.get("scen"), tau=TAU, threshold=args.threshold, sightings=len(meta), reproduces_index=same)
if queries:
    out["oracle_routes"] = oracle_routes()
    print("perfect routes:", out["oracle_routes"])

# ── 1) why same-vehicle pairs are not linked (current configuration) ───────────────────────────────────────────
lab = {i: k for k, c in enumerate(base) for i in c}
pair_ok, sym_ok = time_check("pair"), time_check("sym")
reasons, sims_same, sims_diff = collections.Counter(), [], []
for i, j in itertools.combinations(range(len(meta)), 2):
    if cam[i] == cam[j]:
        continue
    if gid[i] >= 0 and gid[i] == gid[j]:
        sims_same.append(S[i, j])
        if lab.get(i, -1 - i) == lab.get(j, -2 - j):
            reasons["linked"] += 1
            continue
        lo, tp = S[i, j] < TAU, not pair_ok(meta[i], meta[j])
        dir_only = tp and sym_ok(meta[i], meta[j])
        reasons["sim<tau and time" if lo and tp else "sim<tau" if lo else
                "time (direction only)" if dir_only else "time" if tp else "eligible, merge refused"] += 1
    elif gid[i] >= 0 and gid[j] >= 0:
        sims_diff.append(S[i, j])
tot = sum(reasons.values())
out["same_vehicle_pairs"] = {k: [v, round(v / tot, 3)] for k, v in reasons.most_common()}
q = lambda x: [round(float(v), 3) for v in np.percentile(x, [10, 25, 50, 75, 90])]
out["similarity_percentiles_10_25_50_75_90"] = dict(same_vehicle=q(sims_same), different_vehicles=q(sims_diff),
                                                     same_at_or_above_tau=round(float(np.mean(np.array(sims_same) >= TAU)), 3),
                                                     different_at_or_above_tau=round(float(np.mean(np.array(sims_diff) >= TAU)), 4))
print("same-vehicle cross-camera pairs:", out["same_vehicle_pairs"])
print("similarity:", out["similarity_percentiles_10_25_50_75_90"])

# ── 2) the time prior itself: direction coverage of the training GT and what it does to perfect (GT) tracks ──────
if prior is not None:
    train = TRAIN_FOR[cfg["scen"]]
    obs = collections.defaultdict(list)
    for sc in train:
        trk = []
        for c in cams(sc):
            g = load_gt(sc, c)
            for v in np.unique(g[:, 1]):
                f = g[g[:, 1] == v, 0]
                trk.append(dict(cam=c, gid=int(v), t0=float(global_time(sc, c, f.min())), t1=float(global_time(sc, c, f.max()))))
        for a, b in itertools.permutations(trk, 2):
            if a["gid"] == b["gid"] and a["cam"] != b["cam"]:
                obs[(a["cam"], b["cam"])].append((b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2)
    und = {tuple(sorted(k)) for k in obs}
    one_dir = [p for p in und if min(obs[p]) > 0 or max(obs[p]) < 0]
    nveh = [len(obs[p]) for p in und]
    # perfect sightings: S05 GT tracks inside the indexed window, every cross-camera pair of the same vehicle
    gt_tr = []
    for c in eng.cameras:
        g = load_gt(cfg["scen"], c)
        g = g[g[:, 0] <= cfg["max_frames"]]
        for v in np.unique(g[:, 1]):
            f = g[g[:, 1] == v, 0]
            gt_tr.append(dict(cam=c, gid=int(v), t0=float(global_time(cfg["scen"], c, f.min())), t1=float(global_time(cfg["scen"], c, f.max()))))
    by_v = collections.defaultdict(list)
    for t in gt_tr:
        by_v[t["gid"]].append(t)
    gp = collections.Counter()
    for v, ts in by_v.items():
        for a, b in itertools.combinations(ts, 2):
            seen = (a["cam"], b["cam"]) in prior[1]
            gp["pairs"] += 1
            gp["pairs_seen_in_training"] += seen
            if not pair_ok(a, b):
                gp["rejected"] += 1
                gp["rejected_direction_only"] += sym_ok(a, b)
    out["time_prior"] = dict(train=train, camera_pairs=len(und), pairs_one_direction_only=len(one_dir),
                             vehicles_per_pair_median=float(np.median(nveh)), vehicles_per_pair_max=int(max(nveh)),
                             gt_pairs_in_window=gp["pairs"], gt_pairs_with_training_range=gp["pairs_seen_in_training"],
                             gt_pairs_rejected=gp["rejected"], gt_pairs_rejected_direction_only=gp["rejected_direction_only"])
    print("time prior:", out["time_prior"])

# ── 3) fragments: one vehicle, several sightings in one camera ─────────────────────────────────────────────────
frag = collections.Counter()
for v in np.unique(gid[gid >= 0]):
    cc = collections.Counter(cam[gid == v])
    frag["vehicle_cameras"] += len(cc)
    frag["with_2plus_sightings"] += sum(n >= 2 for n in cc.values())
st = [g for g in stitch_groups() if len(g) > 1]
frag["stitched_groups"] = len(st)
labelled = [set(gid[g][gid[g] >= 0]) for g in st]  # CityFlow labels only multi-camera vehicles: -1 = unlabelled
frag["stitched_groups_one_labelled_vehicle"] = sum(len(x) == 1 and len(g) == sum(gid[g] >= 0) for x, g in zip(labelled, st))
frag["stitched_groups_two_labelled_vehicles"] = sum(len(x) >= 2 for x in labelled)
frag["stitched_groups_with_unlabelled"] = len(st) - frag["stitched_groups_one_labelled_vehicle"] - frag["stitched_groups_two_labelled_vehicles"]
out["fragments"] = dict(frag)
print("fragments:", out["fragments"])

# ── 4) variants ─────────────────────────────────────────────────────────────────────────────────────────────────
variants = [("current (pair prior, tau %.2f)" % TAU, dict()),
            ("prior in either direction", dict(mode="sym")),
            ("global time window only", dict(mode="global")),
            ("no time prior", dict(mode="none")),
            ("stitch fragments", dict(stitch=True)),
            ("either direction + stitch", dict(mode="sym", stitch=True))]
variants += [(f"either direction, tau {t:.2f}", dict(mode="sym", tau=t)) for t in (0.72, 0.70, 0.68, 0.65, 0.60)]
variants += [(f"current, tau {t:.2f}", dict(tau=t)) for t in (0.70, 0.65)]
out["variants"] = []
for name, kw in variants:
    cl = run(**kw)
    r = dict(name=name, **kw, **metrics(cl), demo=demo_view(cl) if queries else None)
    if args.vehicle is not None:
        mine = np.where(gid == args.vehicle)[0]
        lab_v = {i: k for k, c in enumerate(cl) for i in c}
        by = collections.defaultdict(set)
        for i in mine:
            by[lab_v.get(i, -1 - i)].add(cam[i])
        r["vehicle_largest_route_cameras"] = max(len(s) for s in by.values())
    out["variants"].append(r)
    d = r["demo"] or {}
    print(f"{name:42s} P {r['pair_precision']:.3f} R {r['pair_recall']:.3f} F1 {r['pair_f1']:.3f} cover {r['camera_coverage']:.3f} full {r['fully_linked']:.3f} "
          f"single {r['single_sightings']} | demo single-cam share {d.get('single_camera_share')} route1 {d.get('route1_correct')} "
          f"route cams {d.get('best_route_camera_recall')}" + (f" | v{args.vehicle} {r['vehicle_largest_route_cameras']} cams" if args.vehicle else ""))

# ── 5) one vehicle, pair by pair ───────────────────────────────────────────────────────────────────────────────
if args.vehicle is not None:
    mine = sorted(np.where(gid == args.vehicle)[0], key=lambda i: meta[i]["t0"])
    rows = []
    for i, j in itertools.combinations(mine, 2):
        if cam[i] == cam[j]:
            continue
        a, b = meta[i], meta[j]
        r = prior[1].get((a["cam"], b["cam"])) if prior else None
        rows.append(dict(a=f"{a['cam']}#{i}", b=f"{b['cam']}#{j}", sim=round(float(S[i, j]), 3),
                         dt=round((b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2, 1),
                         train_range=None if r is None else [round(r[0], 1), round(r[1], 1)],
                         pair_prior=bool(pair_ok(a, b)), either_direction=bool(sym_ok(a, b))))
    qe = next((e for q, e in queries if q["gt_id"] == args.vehicle), None)
    mem = [i for i in mine if qe is not None and cam[i] != next(q for q, _ in queries if q["gt_id"] == args.vehicle)["cam"]]
    out["vehicle"] = dict(id=args.vehicle, sightings=[dict(i=int(i), cam=meta[i]["cam"], t0=meta[i]["t0"], t1=meta[i]["t1"],
                                                           cluster=lab.get(int(i)),
                                                           query_score=None if qe is None else round(float(G[i] @ qe), 3)) for i in mine],
                          perfect_route_score=None if not mem else round(float(core.L.l2n(G[mem].mean(0)) @ qe), 3), pairs=rows)
    print("vehicle:", [(x["cam"], x["query_score"]) for x in out["vehicle"]["sightings"]], "perfect route score", out["vehicle"]["perfect_route_score"])
path = args.out or os.path.join(HERE, "results", f"route_analysis_{os.path.basename(os.path.normpath(args.index))}.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved", path)
