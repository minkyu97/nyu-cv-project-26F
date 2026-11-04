"""Alternative 7: in-camera position cues for cross-camera linking of sightings (report: position-cues.md).

Every sighting (detected track in one camera) has a box per frame. The bottom centre of the box (ground contact) is
mapped to the ground through the inverse of the GPS->image homography of calibration.txt (lens distortion removed
first where given), giving a ground trajectory in metres. Only points whose ground resolution is at most MAX_MPP metres
per pixel are used (far-field points near the horizon have errors of tens of metres). Cues for a cross-camera pair:

  simultaneous (reliable positions overlap in time; overlapping views): ground distance at common times
  handover     (time gap <= HANDOVER_S): distance from the exit point of the earlier sighting to the entry point of the later
  sequential   (larger gap): implied speed exit -> entry; heading of the earlier sighting at its exit and of the later one
               at its entry, compared with the direction between the two points
  none         (a sighting has fewer than 3 reliable points): no position evidence

Protocol (no S05 tuning):
  fit     S04 detected sightings (training scenario; position cues do not depend on the Re-ID model, which was
          trained on S04): thresholds = percentiles of the same-vehicle pairs
  eval    S02 (validation) and S05 (demo, test): cue quality, separability, clustering variants, tab 3 re-ranking
  summary the variant with the best pairwise F1 on S02 is reported on S05

Sighting indexes come from the demo's offline pipeline (../poc-v2/build_index.py) and are stored in
cache/sighting_index/<name> (S02_full, S05_1000: hard links to ../poc-v2/index; S04_full built for this experiment).

  .env312/bin/python alt7_position_cues.py fit
  .venv/bin/python alt7_position_cues.py eval --index S02_full
  .venv/bin/python alt7_position_cues.py eval --index S05_1000 --vehicles 345 344 420
  .env312/bin/python alt7_position_cues.py summary          # -> results/alt7_summary.json + figures
"""
import argparse
import collections
import itertools
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import TRAIN_FOR, cam_dir, gap, learn_time_prior, load_gt, time_ok, video_path  # noqa: E402

IDX_DIR = os.path.join(HERE, "cache", "sighting_index")
RES = os.path.join(HERE, "results")
THR = 0.654          # 'Not found' / listing threshold of the demo (query -> sighting / route score)
TAU_DEMO = 0.70      # route clustering threshold of the demo server (S02-tuned, poc-v2/route-analysis.md §5)
OVERLAP_S = 0.5      # pairs whose reliable ground positions overlap in time by at least this are "simultaneous"
HANDOVER_S = 3.0     # time gap up to which a pair is a "handover" (distance only: speed is ill-defined for tiny gaps)
MAX_MPP = 0.4        # ground resolution limit (metres per vertical pixel at the box bottom); coarser points are not used
KEEP = 0.95          # veto thresholds keep this share of the S04 same-vehicle pairs, per cue


def time_either(q, g, prior):
    """Camera-pair travel-time prior in either direction of travel (as poc-v2 common.time_ok mode "either")."""
    window, ranges = prior
    r = ranges.get((q["cam"], g["cam"]))
    if r is None:
        return gap(q, g) <= window
    d = (g["t0"] + g["t1"]) / 2 - (q["t0"] + q["t1"]) / 2
    m = 10.0 + 0.25 * (r[1] - r[0])
    return r[0] - m <= d <= r[1] + m or r[0] - m <= -d <= r[1] + m


# ── index + ground trajectories ────────────────────────────────────────────────────────────────────────────────
class Index:
    def __init__(self, name):
        d = os.path.join(IDX_DIR, name)
        z = np.load(os.path.join(d, "index.npz"))
        info = json.load(open(os.path.join(d, "index.json")))
        self.name, self.cfg, self.cameras, self.meta = name, info["config"], info["cameras"], info["tracklets"]
        self.stored_clusters = info["clusters"]
        self.G = z["emb"].astype(np.float32)
        rows = z["rows"]
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        cuts = np.searchsorted(rows[:, 0], np.arange(len(self.meta) + 1))
        self.rows = [rows[cuts[i]:cuts[i + 1], 1:] for i in range(len(self.meta))]  # frame, x, y, w, h
        self.cam = np.array([m["cam"] for m in self.meta])
        self.gid = np.array([m["gt_id"] if m["gt_id"] is not None else -1 for m in self.meta])
        self.t0 = np.array([m["t0"] for m in self.meta])
        self.t1 = np.array([m["t1"] for m in self.meta])
        self.S = self.G @ self.G.T
        scen = self.cfg["scen"]
        self.prior = learn_time_prior(TRAIN_FOR[scen]) if scen in TRAIN_FOR else None
        self.window = self.prior[0] if self.prior else learn_time_prior(["S01", "S03"])[0]
        self._ground(scen)

    def _ground(self, scen):
        calib = {}
        for c in self.cameras:
            H = K = D = None
            for line in open(os.path.join(cam_dir(scen, c), "calibration.txt")):
                k, v = line.split(":", 1)
                arr = [[float(x) for x in r.split()] for r in v.split(";")]
                if k.startswith("Homography"):
                    H = np.array(arr)
                elif k.startswith("Intrinsic"):
                    K = np.array(arr)
                elif k.startswith("Distortion"):
                    D = np.array(arr[0])
            calib[c] = (np.linalg.inv(H), K, D)
        self.calib = calib
        g = [v["gps"] for v in self.cameras.values() if v.get("gps")]
        self.lat0, self.lon0 = float(np.mean([p[0] for p in g])), float(np.mean([p[1] for p in g]))
        self.T, self.XY, self.MPP, self.ends, self.raw = [], [], [], [], []
        for i, m in enumerate(self.meta):
            r, cam = self.rows[i], self.cameras[m["cam"]]
            p = np.c_[r[:, 1] + r[:, 3] / 2, r[:, 2] + r[:, 4]]
            xy = self.to_ground(m["cam"], p)
            mpp = np.linalg.norm(self.to_ground(m["cam"], p + np.array([0.0, 1.0])) - xy, axis=1)  # local scale of the map
            t = cam["offset"] + (r[:, 0] - 1) / cam["fps"]
            self.raw.append((t, xy))  # every point, unfiltered (resolution study)
            ok = mpp <= MAX_MPP
            t, xy = t[ok], xy[ok]
            if len(xy) >= 5:  # 5-point running median against box jitter
                pad = np.pad(xy, ((2, 2), (0, 0)), mode="edge")
                xy = np.median(np.stack([pad[k:k + len(xy)] for k in range(5)]), 0)
            self.T.append(t)
            self.XY.append(xy)
            self.MPP.append(mpp)
            if len(t) < 3:
                self.ends.append(None)
                continue
            k = int(max(1, min(10, len(t) // 4)))
            long = len(t) >= 3 * k
            self.ends.append(dict(t_in=float(np.median(t[:k])), t_out=float(np.median(t[-k:])), entry=np.median(xy[:k], 0),
                                  exit=np.median(xy[-k:], 0),
                                  h_in=(np.median(xy[k:2 * k], 0) - np.median(xy[:k], 0)) if long else xy[-1] - xy[0],
                                  h_out=(np.median(xy[-k:], 0) - np.median(xy[-2 * k:-k], 0)) if long else xy[-1] - xy[0]))

    def to_ground(self, cam, pts):
        Hi, K, D = self.calib[cam]
        pts = np.asarray(pts, np.float64)
        if K is not None and D is not None:
            pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        g = (Hi @ np.c_[pts, np.ones(len(pts))].T).T
        g = g[:, :2] / g[:, 2:3]  # (lat, lon)
        return np.c_[(g[:, 1] - self.lon0) * 111320 * np.cos(np.radians(self.lat0)), (g[:, 0] - self.lat0) * 110540]

    def cues(self, i, j):
        """Position cues of a cross-camera pair (order-free), from reliable ground points only."""
        ei, ej = self.ends[i], self.ends[j]
        if ei is None or ej is None:
            return dict(kind="none")
        lo, hi = max(self.T[i][0], self.T[j][0]), min(self.T[i][-1], self.T[j][-1])
        if hi - lo >= OVERLAP_S:
            ts = np.linspace(lo, hi, 10)
            pa = np.c_[np.interp(ts, self.T[i], self.XY[i][:, 0]), np.interp(ts, self.T[i], self.XY[i][:, 1])]
            pb = np.c_[np.interp(ts, self.T[j], self.XY[j][:, 0]), np.interp(ts, self.T[j], self.XY[j][:, 1])]
            return dict(kind="simultaneous", dist=float(np.median(np.linalg.norm(pa - pb, axis=1))))
        a, b = (ei, ej) if ei["t_in"] <= ej["t_in"] else (ej, ei)
        g = b["t_in"] - a["t_out"]
        v = b["entry"] - a["exit"]
        dist = float(np.linalg.norm(v))
        if g < OVERLAP_S and min(self.t1[i], self.t1[j]) - max(self.t0[i], self.t0[j]) >= OVERLAP_S:
            return dict(kind="none")  # seen at the same time, but not both reliably at the same time
        if g <= HANDOVER_S:
            return dict(kind="handover", dist=dist, gap=float(g))

        def cos(h):
            n = np.linalg.norm(h)
            return float(h @ v / (n * dist)) if n >= 1.0 and dist >= 5.0 else None  # undefined when barely moving / close
        return dict(kind="sequential", speed=dist / g * 3.6, gap=float(g), dist=dist, cos_out=cos(a["h_out"]), cos_in=cos(b["h_in"]))

    def pairs(self, window=True):
        """Cross-camera pairs within the global window -> list of (i, j)."""
        out = []
        for i, j in itertools.combinations(range(len(self.meta)), 2):
            if self.cam[i] != self.cam[j] and (not window or gap(self.meta[i], self.meta[j]) <= self.window):
                out.append((i, j))
        return out


# ── gate / bonus from a cue model ───────────────────────────────────────────────────────────────────────────────
def verdict(c, model):
    """'veto' (position contradicts), 'strong' (position clearly agrees) or 'neutral'."""
    if c["kind"] == "none":
        return "neutral"
    if c["kind"] == "simultaneous":
        return "veto" if c["dist"] > model["dist_max"] else "strong" if c["dist"] <= model["dist_strong"] else "neutral"
    if c["kind"] == "handover":
        return "veto" if c["dist"] > model["handover_max"] else "strong" if c["dist"] <= model["handover_strong"] else "neutral"
    cs = [x for x in (c["cos_out"], c["cos_in"]) if x is not None]
    if c["speed"] > model["speed_max"] or any(x < model["cos_min"] for x in cs):
        return "veto"
    if c["speed"] <= model["speed_strong"] and len(cs) == 2 and min(cs) >= model["cos_strong"]:
        return "strong"
    return "neutral"


# ── clustering (arch_lib.cluster_tracklets with an affinity matrix and a seed mask) ───────────────────────────────
def cluster(ix, A, allowed, tau):
    n = len(ix.meta)
    gp = np.maximum(0, np.maximum(ix.t0[None] - ix.t1[:, None], ix.t0[:, None] - ix.t1[None]))
    iu = np.argwhere(np.triu((A >= tau) & allowed & (ix.cam[None] != ix.cam[:, None]), 1))
    iu = iu[np.argsort(-A[iu[:, 0], iu[:, 1]], kind="stable")] if len(iu) else iu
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
        P, Q = members[a], members[b]
        if A[np.ix_(P, Q)].mean() < tau or any(ix.cam[p] == ix.cam[q] and gp[p, q] == 0 for p in P for q in Q):
            continue
        parent[b] = a
        members[a] = P + Q
        del members[b]
    return [m for m in members.values() if len({ix.cam[i] for i in m}) >= 2]


def time_mask(ix, mode):
    n = len(ix.meta)
    M = np.zeros((n, n), bool)
    for i, j in itertools.combinations(range(n), 2):
        a, b = ix.meta[i], ix.meta[j]
        if mode == "global" or ix.prior is None:
            ok = gap(a, b) <= ix.window
        elif mode == "pair":
            ok = time_ok(a, b, ix.prior, "pair")
        else:
            ok = time_either(a, b, ix.prior)
        M[i, j] = M[j, i] = ok
    return M


def metrics(ix, clusters):
    lab = -np.arange(len(ix.meta)) - 1
    for k, c in enumerate(clusters):
        lab[c] = k
    diff = ix.cam[:, None] != ix.cam[None]
    same_pred = (lab[:, None] == lab[None]) & diff
    same_gt = (ix.gid[:, None] == ix.gid[None]) & (ix.gid[:, None] >= 0) & diff
    iu = np.triu_indices(len(ix.meta), 1)
    tp, pp, pos = (same_pred & same_gt)[iu].sum(), same_pred[iu].sum(), same_gt[iu].sum()
    P, R = tp / max(pp, 1), tp / max(pos, 1)
    cov, full = [], []
    for v in np.unique(ix.gid[ix.gid >= 0]):
        mine = np.where(ix.gid == v)[0]
        vc = set(ix.cam[mine])
        if len(vc) < 2:
            continue
        by = collections.defaultdict(set)
        for i in mine:
            by[lab[i]].add(ix.cam[i])
        best = max(len(s) for s in by.values())
        cov.append(best / len(vc))
        full.append(best == len(vc))
    return dict(routes=len(clusters), single=int(len(ix.meta) - sum(len(c) for c in clusters)), pair_precision=round(float(P), 3),
                pair_recall=round(float(R), 3), pair_f1=round(float(2 * P * R / max(P + R, 1e-9)), 3),
                coverage=round(float(np.mean(cov)), 3), fully_linked=round(float(np.mean(full)), 3))


# ── dataset queries (as poc-v2 core.Engine.dataset_queries / query_crop) ─────────────────────────────────────────
def dataset_queries(ix):
    import arch_lib as L
    from PIL import Image
    import reid_models

    cams_of = collections.defaultdict(set)
    for m in ix.meta:
        if m["gt_id"] is not None and m["gt_id"] >= 0:
            cams_of[m["gt_id"]].add(m["cam"])
    best = {}
    for cam in ix.cameras:
        gt = load_gt(ix.cfg["scen"], cam)
        for r in gt[gt[:, 0] <= ix.cfg["max_frames"]]:
            g, area = int(r[1]), r[4] * r[5]
            if len(cams_of.get(g, ())) >= 2 and area > best.get(g, (0,))[0]:
                best[g] = (area, cam, int(r[0]), [float(v) for v in r[2:6]])
    emb = reid_models.build(ix.cfg["reid"])
    out = []
    for g, (_, cam, f, box) in sorted(best.items()):
        others = sorted(cams_of[g] - {cam})
        if not others:
            continue
        cap = cv2.VideoCapture(video_path(ix.cfg["scen"], cam))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, img = cap.read()
        crop = cv2.cvtColor(L.crop(img, box), cv2.COLOR_BGR2RGB)
        out.append(dict(gt_id=g, cam=cam, cams=others, e=L.l2n(emb([Image.fromarray(crop)])[0])))
    return out


def demo_view(ix, clusters, queries):
    import arch_lib as L
    inc = {i for c in clusters for i in c}
    groups = clusters + [[i] for i in range(len(ix.meta)) if i not in inc]
    nl, ns, r1, cov = [], [], [], []
    for q in queries:
        listed = []
        for g in groups:
            mem = [i for i in g if ix.cam[i] != q["cam"]]
            if mem:
                s = float(L.l2n(ix.G[mem].mean(0)) @ q["e"])
                if s >= THR:
                    listed.append((s, mem))
        listed.sort(key=lambda x: -x[0])
        nl.append(len(listed))
        ns.append(sum(len(set(ix.cam[m])) == 1 for _, m in listed))
        r1.append(bool(listed) and np.mean(ix.gid[listed[0][1]] == q["gt_id"]) > 0.5)
        first = next((m for _, m in listed if np.mean(ix.gid[m] == q["gt_id"]) > 0.5), None)
        cov.append(0.0 if first is None else len(set(ix.cam[[i for i in first if ix.gid[i] == q["gt_id"]]]) & set(q["cams"])) / len(q["cams"]))
    return dict(queries=len(queries), routes_listed=round(float(np.mean(nl)), 2), single_share=round(float(np.sum(ns) / max(np.sum(nl), 1)), 3),
                route1=round(float(np.mean(r1)), 3), route_cams=round(float(np.mean(cov)), 3))


def tab3(ix, queries, check):
    """Tab 3 after confirmation: listed sightings (score >= THR), the user confirms the best correct one; default timeline
    = confirmed + per camera the best listed sighting that passes check(anchor, j)."""
    pr, rc, lost = [], [], []
    for q in queries:
        s = ix.G @ q["e"]
        listed = [j for j in np.argsort(-s) if s[j] >= THR and ix.cam[j] != q["cam"]]
        a = next((j for j in listed if ix.gid[j] == q["gt_id"]), None)
        if a is None:
            continue
        pick, seen = [a], {ix.cam[a]}
        for j in listed:
            ok = j == a or check(a, j)
            if not ok and ix.gid[j] == q["gt_id"]:
                lost.append(1)
            if ok and ix.cam[j] not in seen:
                pick.append(j)
                seen.add(ix.cam[j])
        pr.append(np.mean(ix.gid[pick] == q["gt_id"]))
        rc.append(len({ix.cam[j] for j in pick if ix.gid[j] == q["gt_id"]} & set(q["cams"])) / len(q["cams"]))
    return dict(queries=len(pr), precision=round(float(np.mean(pr)), 3), camera_recall=round(float(np.mean(rc)), 3),
                correct_rejected_per_query=round(float(len(lost) / max(len(pr), 1)), 2))


# ── stages ──────────────────────────────────────────────────────────────────────────────────────────────────────
def cue_table(ix, pairs):
    rows = []
    for i, j in pairs:
        c = ix.cues(i, j)
        same = ix.gid[i] >= 0 and ix.gid[i] == ix.gid[j]
        diff = ix.gid[i] >= 0 and ix.gid[j] >= 0 and ix.gid[i] != ix.gid[j]
        rows.append(dict(i=i, j=j, same=bool(same), diff=bool(diff), sim=float(ix.S[i, j]), **c))
    return rows


def pct(x, q):
    return round(float(np.percentile(x, q)), 3) if len(x) else None


def describe(rows):
    out = {}
    for lab, sel in (("same", lambda r: r["same"]), ("different", lambda r: r["diff"]), ("different_sim>=0.5", lambda r: r["diff"] and r["sim"] >= 0.5)):
        R = [r for r in rows if sel(r)]
        sq, sm = [r for r in R if r["kind"] == "sequential"], [r for r in R if r["kind"] == "simultaneous"]
        ho = [r for r in R if r["kind"] == "handover"]
        co = [x for r in sq for x in (r["cos_out"], r["cos_in"]) if x is not None]
        out[lab] = dict(pairs=len(R), sequential=len(sq), simultaneous=len(sm), handover=len(ho), none=sum(r["kind"] == "none" for r in R),
                        handover_dist_m_p10_50_90=[pct([r["dist"] for r in ho], q) for q in (10, 50, 90)],
                        speed_kmh_p10_50_90=[pct([r["speed"] for r in sq], q) for q in (10, 50, 90)],
                        heading_cos_p10_50_90=[pct(co, q) for q in (10, 50, 90)],
                        heading_towards_share=round(float(np.mean(np.array(co) > 0)), 3) if co else None,
                        dist_m_p10_50_90=[pct([r["dist"] for r in sm], q) for q in (10, 50, 90)])
    return out


def quantiles(rows):
    """0..100 % quantiles of each cue for same vehicles and for appearance-confusable different vehicles (figures)."""
    q = np.linspace(0, 100, 101)
    out = {}
    for lab, sel in (("same", lambda r: r["same"]), ("different_sim>=0.5", lambda r: r["diff"] and r["sim"] >= 0.5)):
        R = [r for r in rows if sel(r)]
        sq, sm = [r for r in R if r["kind"] == "sequential"], [r for r in R if r["kind"] == "simultaneous"]
        hd = [min(r["cos_out"], r["cos_in"]) for r in sq if r["cos_out"] is not None and r["cos_in"] is not None]
        out[lab] = {k: [round(float(v), 3) for v in np.percentile(x, q)] if len(x) else []
                    for k, x in (("speed", [r["speed"] for r in sq]), ("heading", hd), ("dist", [r["dist"] for r in sm]),
                                 ("handover", [r["dist"] for r in R if r["kind"] == "handover"]))}
    return out


def auc(pos, neg):
    """P(score of a positive > score of a negative); higher score = more 'same vehicle'."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    allv = np.r_[pos, neg]
    ranks = np.argsort(np.argsort(allv)) + 1.0
    return round(float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


def separability(rows):
    """AUC of each cue for same vs different labelled vehicles, among appearance-confusable pairs (similarity >= 0.5)."""
    conf = [r for r in rows if (r["same"] or r["diff"]) and r["sim"] >= 0.5]
    out = {}
    for name, sel, score in (("appearance", lambda r: True, lambda r: r["sim"]),
                             ("sequential: implied speed (lower = same)", lambda r: r["kind"] == "sequential", lambda r: -r["speed"]),
                             ("sequential: heading (min of exit / entry cosine)", lambda r: r["kind"] == "sequential" and r["cos_out"] is not None and r["cos_in"] is not None,
                              lambda r: min(r["cos_out"], r["cos_in"])),
                             ("simultaneous: ground distance (lower = same)", lambda r: r["kind"] == "simultaneous", lambda r: -r["dist"]),
                             ("handover: exit-entry distance (lower = same)", lambda r: r["kind"] == "handover", lambda r: -r["dist"])):
        R = [r for r in conf if sel(r)]
        out[name] = dict(pairs=len(R), auc=auc([score(r) for r in R if r["same"]], [score(r) for r in R if r["diff"]]))
    return out


def resolution_study(ix):
    """Same-vehicle pairs seen at the same time (all points, unfiltered): ground distance by the coarser resolution of the
    two points. Motivates MAX_MPP."""
    d, rr = [], []
    for i, j in itertools.combinations(range(len(ix.meta)), 2):
        if ix.cam[i] == ix.cam[j] or ix.gid[i] < 0 or ix.gid[i] != ix.gid[j]:
            continue
        lo, hi = max(ix.t0[i], ix.t0[j]), min(ix.t1[i], ix.t1[j])
        if hi - lo < OVERLAP_S:
            continue
        (ta, xa), (tb, xb) = ix.raw[i], ix.raw[j]
        for t in np.linspace(lo, hi, 10):
            d.append(np.hypot(np.interp(t, ta, xa[:, 0]) - np.interp(t, tb, xb[:, 0]), np.interp(t, ta, xa[:, 1]) - np.interp(t, tb, xb[:, 1])))
            rr.append(max(np.interp(t, ta, ix.MPP[i]), np.interp(t, tb, ix.MPP[j])))
    d, rr = np.array(d), np.array(rr)
    out = []
    for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, np.inf)):
        m = (rr >= lo) & (rr < hi)
        out.append(dict(mpp=[lo, None if np.isinf(hi) else hi], samples=int(m.sum()), dist_median=pct(d[m], 50), dist_p90=pct(d[m], 90)))
    allm = np.concatenate(ix.MPP)
    return dict(bins=out, points_mpp_p10_50_90=[pct(allm, q) for q in (10, 50, 90)])


def stage_fit(a):
    ix = Index("S04_full")
    rows = cue_table(ix, ix.pairs())
    same = [r for r in rows if r["same"]]
    sq, sm = [r for r in same if r["kind"] == "sequential"], [r for r in same if r["kind"] == "simultaneous"]
    ho = [r for r in same if r["kind"] == "handover"]
    co = [x for r in sq for x in (r["cos_out"], r["cos_in"]) if x is not None]
    model = dict(fit_on="S04_full (detected sightings, GT-labelled)", keep=KEEP, max_mpp=MAX_MPP, handover_s=HANDOVER_S,
                 speed_max=pct([r["speed"] for r in sq], 100 * KEEP), cos_min=pct(co, 100 * (1 - KEEP)),
                 dist_max=pct([r["dist"] for r in sm], 100 * KEEP), handover_max=pct([r["dist"] for r in ho], 100 * KEEP),
                 speed_strong=pct([r["speed"] for r in sq], 75), cos_strong=pct(co, 25), dist_strong=pct([r["dist"] for r in sm], 50),
                 handover_strong=pct([r["dist"] for r in ho], 50),
                 same_pairs=dict(sequential=len(sq), simultaneous=len(sm), handover=len(ho), none=sum(r["kind"] == "none" for r in same)))
    for lab in ("same", "different"):  # how the fitted model labels the training pairs
        R = [r for r in rows if r[lab if lab == "same" else "diff"]]
        v = collections.Counter(verdict(r, model) for r in R)
        model[f"train_{lab}_verdicts"] = {k: round(v[k] / max(len(R), 1), 3) for k in ("veto", "neutral", "strong")}
    out = dict(model=model, cues=describe(rows), ground_speed=ground_speed(ix), resolution_study=resolution_study(ix))
    json.dump(out, open(os.path.join(RES, "alt7_cue_model.json"), "w"), indent=1)
    print(json.dumps(model, indent=1))


def ground_speed(ix):
    sp = []
    for e in ix.ends:
        if e is not None and e["t_out"] - e["t_in"] >= 2:
            sp.append(np.linalg.norm(e["exit"] - e["entry"]) / (e["t_out"] - e["t_in"]) * 3.6)
    sp = np.array(sp)
    reliable = np.concatenate([m <= MAX_MPP for m in ix.MPP])
    return dict(points_reliable_share=round(float(reliable.mean()), 3), sightings_with_cues=sum(e is not None for e in ix.ends),
                sightings=len(ix.meta), moving_2s=len(sp), kmh_p10_50_90=[pct(sp, q) for q in (10, 50, 90)], share_3_to_90=round(float(np.mean((sp >= 3) & (sp <= 90))), 3))


def stage_eval(a):
    model = json.load(open(os.path.join(RES, "alt7_cue_model.json")))["model"]
    ix = Index(a.index)
    n = len(ix.meta)
    rows = cue_table(ix, ix.pairs())
    V = np.full((n, n), "", dtype=object)
    for r in rows:
        V[r["i"], r["j"]] = V[r["j"], r["i"]] = verdict(r, model)
    veto, strong = V == "veto", V == "strong"
    out = dict(index=a.index, sightings=n, ground_speed=ground_speed(ix), cues=describe(rows), separability=separability(rows),
               quantiles=quantiles(rows))
    # verdicts on labelled pairs: how often does the gate keep / boost same and different vehicles?
    for lab, sel in (("same", lambda r: r["same"]), ("different", lambda r: r["diff"]), ("different_sim>=0.5", lambda r: r["diff"] and r["sim"] >= 0.5)):
        R = [r for r in rows if sel(r)]
        c = collections.Counter(V[r["i"], r["j"]] for r in R)
        out.setdefault("verdicts", {})[lab] = {k: round(c[k] / max(len(R), 1), 3) for k in ("veto", "neutral", "strong")}
    masks = {m: time_mask(ix, m) for m in ("pair", "either", "global")}
    # sanity: the re-implementation reproduces the stored routes of the index (tau of the index, ordered prior)
    base = cluster(ix, ix.S, masks["pair"] if ix.prior else masks["global"], ix.cfg["tau"])
    out["reproduces_stored_routes"] = sorted(map(sorted, base)) == sorted(map(sorted, ix.stored_clusters))
    print(a.index, "reproduces stored routes:", out["reproduces_stored_routes"])
    queries = dataset_queries(ix)
    variants = [("stored (tau %.2f, ordered prior)" % ix.cfg["tau"], dict(tau=ix.cfg["tau"], prior="pair", veto=False, delta=0.0)),
                ("demo (tau 0.70, either direction)", dict(tau=TAU_DEMO, prior="either", veto=False, delta=0.0))]
    for tau in (0.70, 0.67, 0.65):
        for vt in (False, True):
            for dl in ((0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20) if not vt else (0.0, 0.06, 0.12)):
                if (tau, vt, dl) != (TAU_DEMO, False, 0.0):
                    variants.append((f"either, tau {tau:.2f}, veto {'on' if vt else 'off'}, bonus {dl:.2f}", dict(tau=tau, prior="either", veto=vt, delta=dl)))
    for vt, dl in ((False, 0.12), (True, 0.12)):
        variants.append((f"position instead of camera-pair prior (global window), tau 0.70, veto {'on' if vt else 'off'}, bonus {dl:.2f}",
                         dict(tau=0.70, prior="global", veto=vt, delta=dl)))
    out["variants"] = []
    for name, v in variants:
        A = ix.S + v["delta"] * strong - (2.0 * veto if v["veto"] else 0.0)
        cl = cluster(ix, A, masks[v["prior"]], v["tau"])
        r = dict(name=name, **v, **metrics(ix, cl), demo=demo_view(ix, cl, queries))
        if a.vehicles:
            r["vehicles"] = {}
            for g in a.vehicles:
                mine = set(np.where(ix.gid == g)[0])
                r["vehicles"][str(g)] = sorted([sorted(ix.cam[i] + ("" if ix.gid[i] == g else f"(gt {ix.gid[i]})") for i in c)
                                               for c in cl if mine & set(c)], key=len, reverse=True)
        out["variants"].append(r)
        print(f"{name:85s} P {r['pair_precision']:.3f} R {r['pair_recall']:.3f} F1 {r['pair_f1']:.3f} cov {r['coverage']:.3f} | "
              f"single {r['demo']['single_share']:.3f} route1 {r['demo']['route1']:.3f} cams {r['demo']['route_cams']:.3f}")
    # tab 3: checks of the re-ranking after confirmation
    tm = {"either": lambda x, y: masks["either"][x, y], "pair": lambda x, y: masks["pair"][x, y]}
    out["tab3"] = {"camera-pair prior, ordered": tab3(ix, queries, tm["pair"]),
                   "camera-pair prior, either direction (demo)": tab3(ix, queries, tm["either"]),
                   "either direction + position veto": tab3(ix, queries, lambda x, y: masks["either"][x, y] and not veto[x, y]),
                   "position veto + global window (no camera-pair prior)": tab3(ix, queries, lambda x, y: masks["global"][x, y] and not veto[x, y]),
                   "either direction, or strong position agreement": tab3(ix, queries, lambda x, y: masks["either"][x, y] or strong[x, y])}
    for k, v in out["tab3"].items():
        print("tab 3:", k, v)
    json.dump(out, open(os.path.join(RES, f"alt7_position_cues_{a.index}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def stage_summary(a):
    s02 = json.load(open(os.path.join(RES, "alt7_position_cues_S02_full.json")))
    s05 = json.load(open(os.path.join(RES, "alt7_position_cues_S05_1000.json")))
    cand = [v for v in s02["variants"] if v["prior"] == "either"]
    best = max(cand, key=lambda v: (round(v["pair_f1"], 2), v["pair_precision"]))  # F1 to 2 decimals, then precision
    pick = lambda res, name: next(v for v in res["variants"] if v["name"] == name)
    out = dict(selection="highest pairwise F1 on S02 (rounded to 0.01), ties by precision; prior 'either' variants",
               selected=best["name"], S02=dict(demo=pick(s02, "demo (tau 0.70, either direction)"), selected=best),
               S05=dict(stored=s05["variants"][0], demo=pick(s05, "demo (tau 0.70, either direction)"), selected=pick(s05, best["name"])))
    json.dump(out, open(os.path.join(RES, "alt7_summary.json"), "w"), indent=1)
    print("selected on S02:", best["name"])
    plot(s02, s05, json.load(open(os.path.join(RES, "alt7_cue_model.json")))["model"], best["name"])
    for sc in ("S02", "S05"):
        for k, v in out[sc].items():
            print(f"  {sc} {k:9s} P {v['pair_precision']:.3f} R {v['pair_recall']:.3f} F1 {v['pair_f1']:.3f} cov {v['coverage']:.3f} "
                  f"single {v['demo']['single_share']:.3f} route1 {v['demo']['route1']:.3f} cams {v['demo']['route_cams']:.3f}")


def plot(s02, s05, model, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, GRID, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"  # validated pair
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    fdir = os.path.join(RES, "figures")
    os.makedirs(fdir, exist_ok=True)
    # 1) cue distributions on S05 (test) with the gate thresholds fitted on S04
    q = s05["quantiles"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    specs = [("speed", "implied speed exit → entry (km/h)", True, [(model["speed_max"], "veto above"), (model["speed_strong"], "strong below")]),
             ("heading", "heading agreement (min of exit / entry cosine)", False, [(model["cos_min"], "veto below"), (model["cos_strong"], "strong above")]),
             ("dist", "ground distance at the same time (m)", True, [(model["dist_max"], "veto above"), (model["dist_strong"], "strong below")])]
    for ax, (k, xl, logx, lines) in zip(axes, specs):
        for lab, col, name in (("same", BLUE, "same vehicle"), ("different_sim>=0.5", ORANGE, "different vehicles, similarity ≥ 0.5")):
            v = q[lab][k]
            if v:
                ax.plot(v, np.linspace(0, 1, len(v)), color=col, lw=2, label=name)
        for (x, t), y in zip(lines, (0.30, 0.12)):  # veto label higher, strong label lower: they never overlap
            ax.axvline(x, color=INK2, lw=1, ls="--")
            ax.annotate(f"{t} {x:.3g}", (x, y), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=7, color=INK2,
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none"))
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of pairs at or below x")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.suptitle("Position cues on S05 (demo index): cumulative distributions; dashed lines = thresholds fitted on S04", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(os.path.join(fdir, "alt7_cue_distributions.png"), dpi=170)
    plt.close(fig)
    # 2) clustering variants: pairwise precision vs recall
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, res, title in ((axes[0], s02, "S02 (validation, selection)"), (axes[1], s05, "S05 (demo, test)")):
        for v in res["variants"]:
            if v["prior"] != "either":
                continue
            col = BLUE if v["veto"] else ORANGE
            mk = {0.70: "o", 0.67: "s", 0.65: "^"}[round(v["tau"], 2)]
            ax.scatter(v["pair_recall"], v["pair_precision"], s=18 + 400 * v["delta"], marker=mk, facecolor=col, edgecolor=SURF, lw=0.8, alpha=0.9, zorder=3)
        for name, txt in (("demo (tau 0.70, either direction)", "demo now"), (selected, "selected on S02")):
            v = next(x for x in res["variants"] if x["name"] == name)
            ax.scatter(v["pair_recall"], v["pair_precision"], s=140, facecolor="none", edgecolor=INK, lw=1.5, zorder=4)
            ax.annotate(txt, (v["pair_recall"], v["pair_precision"]), xytext=(8, -12 if txt == "demo now" else 8), textcoords="offset points", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("pairwise recall")
        ax.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("pairwise precision")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=BLUE, label="position veto on"), Line2D([], [], marker="o", ls="", color=ORANGE, label="veto off"),
          Line2D([], [], marker="o", ls="", color=INK2, label="τ 0.70"), Line2D([], [], marker="s", ls="", color=INK2, label="τ 0.67"),
          Line2D([], [], marker="^", ls="", color=INK2, label="τ 0.65")]
    fig.legend(handles=hs, frameon=False, fontsize=8, loc="lower center", ncol=5, title="marker size = bonus δ (0 – 0.20)", title_fontsize=8)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(os.path.join(fdir, "alt7_variants_pr.png"), dpi=170)
    plt.close(fig)
    print("figures:", os.path.join(fdir, "alt7_cue_distributions.png"), os.path.join(fdir, "alt7_variants_pr.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("stage", choices=["fit", "eval", "summary"])
    ap.add_argument("--index", default="S05_1000", help="cache/sighting_index/<name> (eval)")
    ap.add_argument("--vehicles", nargs="*", type=int, default=[], help="GT vehicles whose routes are listed per variant (eval)")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {"fit": stage_fit, "eval": stage_eval, "summary": stage_summary}[args.stage](args)
