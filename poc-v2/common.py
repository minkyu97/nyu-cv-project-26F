"""Shared helpers (copied in experiments/, poc-sam/, poc-v2/): dataset access, time sync, resource guards, evaluation."""
import collections
import glob
import json
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(ROOT), "dataset", "AICity22_Track1_MTMC_Tracking")
OUT = os.path.join(ROOT, "results")
SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation", "S06": "test"}
GiB = 1024**3


# ── dataset ─────────────────────────────────────────────────────────
def cam_dir(scen, cam):
    return os.path.join(DATA, SPLIT_OF[scen], scen, cam)


def cams(scen):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, SPLIT_OF[scen], scen, "c*")))


def video_path(scen, cam):
    return os.path.join(cam_dir(scen, cam), "vdo.avi")


def load_gt(scen, cam):
    """GT rows [frame(1-based), id, x, y, w, h] (only vehicles seen by >=2 cameras are annotated)."""
    a = np.loadtxt(os.path.join(cam_dir(scen, cam), "gt", "gt.txt"), delimiter=",", ndmin=2)
    return a[:, :6].astype(np.float64)


def load_roi(scen, cam):
    return cv2.imread(os.path.join(cam_dir(scen, cam), "roi.jpg"), cv2.IMREAD_GRAYSCALE) > 127


def _kv(path):
    d = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            d[p[0]] = float(p[1])
    return d


def cam_offset(scen, cam):
    return _kv(os.path.join(DATA, "cam_timestamp", f"{scen}.txt"))[cam]


def cam_fps(scen, cam):
    return 8.0 if (scen, cam) == ("S03", "c015") else 10.0


def global_time(scen, cam, frame):
    """Synchronized time (s) of a 1-based frame index."""
    return cam_offset(scen, cam) + (np.asarray(frame) - 1) / cam_fps(scen, cam)


def iter_frames(path, start=1, end=None, step=1):
    """Yield (frame_idx_1based, BGR frame) sequentially; decoding is cheap (~250 fps at 1080p)."""
    cap = cv2.VideoCapture(path)
    if start > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    idx = start
    while end is None or idx <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start) % step == 0:
            yield idx, frame
        idx += 1
    cap.release()


def num_frames(scen, cam):
    return int(_kv(os.path.join(DATA, "cam_framenum", f"{scen}.txt"))[cam])


# ── resources ───────────────────────────────────────────────────────
def gpu_guard(fraction=0.85):
    """Make CUDA OOM raise inside PyTorch instead of spilling into Windows shared memory (WSL sysmem fallback)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def rss_gib():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) * 1024 / GiB
    return float("nan")


def peak_rss_gib():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) * 1024 / GiB
    return float("nan")


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0


def save_json(obj, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


# ── boxes / evaluation ──────────────────────────────────────────────
def iou_matrix(a, b):
    """IoU between xywh boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def eval_tracks_vs_gt(pred, gt, iou_thr=0.3, frames=None):
    """Single-camera tracking quality against the (partial) CityFlow GT.

    pred, gt: arrays [frame, id, x, y, w, h]. Because GT only covers vehicles that appear in >=2 cameras,
    predictions that overlap no GT box (IoU < iou_thr) are dropped before computing identity metrics
    ("GT-masked"), so unannotated vehicles are not counted as false positives.
    CityFlowV2 GT boxes are padded (~2x the area of a tight box), so the default match threshold is IoU 0.3.
    """
    import motmetrics as mm

    if frames is not None:
        lo, hi = frames
        gt = gt[(gt[:, 0] >= lo) & (gt[:, 0] <= hi)]
        pred = pred[(pred[:, 0] >= lo) & (pred[:, 0] <= hi)]
    acc = mm.MOTAccumulator(auto_id=False)
    gt_by_f = collections.defaultdict(list)
    pr_by_f = collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for r in pred:
        pr_by_f[int(r[0])].append(r)
    n_det_match = 0
    kept_pred = []
    for f in sorted(set(gt_by_f) | set(pr_by_f)):
        g = np.array(gt_by_f.get(f, []), float).reshape(-1, 6)
        p = np.array(pr_by_f.get(f, []), float).reshape(-1, 6)
        if len(p) and len(g):
            ious = iou_matrix(g[:, 2:6], p[:, 2:6])
            p = p[ious.max(0) >= iou_thr]  # GT mask
        elif len(p):
            p = p[:0]
        kept_pred.append(p)
        ious = iou_matrix(g[:, 2:6], p[:, 2:6])
        dist = np.where(ious >= iou_thr, 1 - ious, np.nan)
        acc.update(g[:, 1].astype(int).tolist(), p[:, 1].astype(int).tolist(), dist, frameid=f)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "idp", "idr", "recall", "num_switches", "num_fragmentations",
                                 "mostly_tracked", "num_unique_objects"], name="x")
    res = {k: float(s[k].iloc[0]) for k in s.columns}
    # fragmentation of GT tracklets into predicted ids (via per-frame matches)
    ev = acc.mot_events
    m = ev[ev.Type.isin(["MATCH", "SWITCH"])]
    per_gt = m.groupby("OId")["HId"].nunique()
    res["pred_ids_per_gt_track"] = float(per_gt.mean()) if len(per_gt) else float("nan")
    # majority-id coverage: share of each GT tracklet's frames covered by its dominant predicted id
    cov = []
    gt_len = collections.Counter(gt[:, 1].astype(int))
    for oid, grp in m.groupby("OId"):
        cov.append(grp["HId"].value_counts().iloc[0] / gt_len[int(oid)])
    res["dominant_id_coverage"] = float(np.mean(cov)) if cov else 0.0
    res["gt_tracks"] = int(len(gt_len))
    return res


def mask_to_box_largest_cc(mask):
    """xywh box of the largest connected component (robust to stray mask pixels)."""
    m = mask.astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[i]
    return float(x), float(y), float(w), float(h)


# ── synchronized-time priors (learned from training scenarios) ───────
def gap(a, b):
    return max(0.0, b["t0"] - a["t1"], a["t0"] - b["t1"])


TRAIN_FOR = {"S02": ["S01"], "S05": ["S04"]}  # training scenario(s) used to learn the time prior (S04 shares cameras with S05)


def learn_time_prior(train_scens):
    """From GT of training scenarios: global window (99th pct gap) and per ordered camera pair range of
    centre-time differences between consecutive sightings of the same vehicle."""
    gaps, pair = [], collections.defaultdict(list)
    for sc in train_scens:
        trk = []
        for c in cams(sc):
            g = load_gt(sc, c)
            for i in np.unique(g[:, 1]):
                f = g[g[:, 1] == i, 0]
                trk.append(dict(cam=c, gid=int(i), t0=float(global_time(sc, c, f.min())), t1=float(global_time(sc, c, f.max()))))
        for a in trk:
            for b in trk:
                if a["gid"] == b["gid"] and a["cam"] != b["cam"]:
                    gaps.append(gap(a, b))
                    pair[(a["cam"], b["cam"])].append((b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2)
    ranges = {k: (min(v), max(v)) for k, v in pair.items()}
    return float(np.percentile(gaps, 99)), ranges


def time_ok(q, g, prior, mode):
    """mode "global": gap within the global window; "pair": centre-time difference inside the (widened) range of the
    ordered camera pair seen in training; "either": the same range, but in either direction of travel (the training
    range of a camera pair often comes from a few vehicles driving one way, poc-v2/route-analysis.md §4.3)."""
    window, ranges = prior
    if mode == "global":
        return gap(q, g) <= window
    d = (g["t0"] + g["t1"]) / 2 - (q["t0"] + q["t1"]) / 2
    r = ranges.get((q["cam"], g["cam"]))
    if r is None:  # camera pair never seen in training -> fall back to the global window
        return gap(q, g) <= window
    m = 10.0 + 0.25 * (r[1] - r[0])
    if mode == "either":
        return r[0] - m <= d <= r[1] + m or r[0] - m <= -d <= r[1] + m
    return r[0] - m <= d <= r[1] + m
