"""Shared helpers of the SAM PoC: dataset access, resource guards, box utilities and tracking evaluation."""
import collections
import glob
import json
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "..", "dataset", "AICity22_Track1_MTMC_Tracking")
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "cache")
SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation", "S06": "test"}
GiB = 1024**3


# ── dataset ─────────────────────────────────────────────────────────────────────────────────────────────────────
def cam_dir(scen, cam):
    return os.path.join(DATA, SPLIT_OF[scen], scen, cam)


def cams(scen):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, SPLIT_OF[scen], scen, "c*")))


def video_path(scen, cam):
    return os.path.join(cam_dir(scen, cam), "vdo.avi")


def load_gt(scen, cam):
    """GT rows [frame (1-based), id, x, y, w, h]. Only vehicles seen by two or more cameras are annotated."""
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


def num_frames(scen, cam):
    return int(_kv(os.path.join(DATA, "cam_framenum", f"{scen}.txt"))[cam])


def iter_frames(path, start=1, end=None, step=1):
    """Yield (1-based frame index, BGR frame) sequentially."""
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


# ── resources ───────────────────────────────────────────────────────────────────────────────────────────────────
def gpu_guard(fraction=0.85):
    """Cap the CUDA memory of this process, so that running out of memory raises inside PyTorch instead of spilling into
    system memory (the WSL2 / Windows driver falls back to shared system memory and slows down by orders of magnitude)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def peak_rss_gib():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024 / GiB
    except OSError:
        pass
    import resource  # macOS: ru_maxrss in bytes

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GiB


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


# ── boxes / evaluation ──────────────────────────────────────────────────────────────────────────────────────────
def iou_matrix(a, b):
    """IoU between xywh boxes a (N, 4) and b (M, 4)."""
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


def mask_to_box_largest_cc(mask):
    """xywh box of the largest connected component of a binary mask (robust to stray mask pixels); None if empty."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[i]
    return float(x), float(y), float(w), float(h)


def eval_tracks_vs_gt(pred, gt, iou_thr=0.3, frames=None):
    """Single-camera tracking quality against the partial CityFlowV2 GT.

    pred, gt: arrays [frame, id, x, y, w, h]. The GT covers only vehicles that appear in two or more cameras, so
    predictions that overlap no GT box (IoU < iou_thr) are dropped before the identity metrics are computed
    ("GT-masked"); unannotated vehicles are therefore not counted as false positives. GT boxes are padded (about twice
    the area of a tight box), hence the default match threshold of IoU 0.3.
    """
    import motmetrics as mm

    if frames is not None:
        lo, hi = frames
        gt = gt[(gt[:, 0] >= lo) & (gt[:, 0] <= hi)]
        pred = pred[(pred[:, 0] >= lo) & (pred[:, 0] <= hi)]
    acc = mm.MOTAccumulator(auto_id=False)
    gt_by_f, pr_by_f = collections.defaultdict(list), collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for r in pred:
        pr_by_f[int(r[0])].append(r)
    for f in sorted(set(gt_by_f) | set(pr_by_f)):
        g = np.array(gt_by_f.get(f, []), float).reshape(-1, 6)
        p = np.array(pr_by_f.get(f, []), float).reshape(-1, 6)
        if len(p) and len(g):
            p = p[iou_matrix(g[:, 2:6], p[:, 2:6]).max(0) >= iou_thr]  # GT mask
        elif len(p):
            p = p[:0]
        ious = iou_matrix(g[:, 2:6], p[:, 2:6])
        acc.update(g[:, 1].astype(int).tolist(), p[:, 1].astype(int).tolist(), np.where(ious >= iou_thr, 1 - ious, np.nan), frameid=f)
    s = mm.metrics.create().compute(acc, metrics=["idf1", "idp", "idr", "recall", "num_switches", "num_fragmentations",
                                                  "mostly_tracked", "num_unique_objects"], name="x")
    res = {k: float(s[k].iloc[0]) for k in s.columns}
    ev = acc.mot_events
    m = ev[ev.Type.isin(["MATCH", "SWITCH"])]
    per_gt = m.groupby("OId")["HId"].nunique()
    res["pred_ids_per_gt_track"] = float(per_gt.mean()) if len(per_gt) else float("nan")
    res["gt_tracks"] = int(len(np.unique(gt[:, 1])))
    return res


def gt_labels(tracklets, gt, iou_thr=0.3):
    """GT vehicle id of each tracklet (evaluation only): majority id of per-frame Hungarian matches with IoU >= iou_thr,
    kept if it covers at least max(3, 50 %) of the tracklet frames inside that id's annotated span.
    tracklets: {tid: rows [frame, id, x, y, w, h, ...]} -> {tid: GT id or -1}"""
    from scipy.optimize import linear_sum_assignment

    gt_by_f, by_f = collections.defaultdict(list), collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for tid, t in tracklets.items():
        for r in t:
            by_f[int(r[0])].append((tid, r))
    votes = collections.defaultdict(collections.Counter)
    for f, items in by_f.items():
        if f not in gt_by_f:
            continue
        gf, pf = np.array(gt_by_f[f]), np.array([r for _, r in items])
        m = iou_matrix(pf[:, 2:6], gf[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_thr:
                votes[items[i][0]][int(gf[j, 1])] += 1
    span = {int(i): (gt[gt[:, 1] == i, 0].min(), gt[gt[:, 1] == i, 0].max()) for i in np.unique(gt[:, 1])}
    out = {}
    for tid, t in tracklets.items():
        gid, cnt = votes[tid].most_common(1)[0] if votes[tid] else (-1, 0)
        if gid >= 0:
            inside = int(((t[:, 0] >= span[gid][0]) & (t[:, 0] <= span[gid][1])).sum())
            gid = gid if cnt >= max(3, 0.5 * inside) else -1
        out[tid] = int(gid)
    return out
