"""Shared helpers of the crop selection experiment: dataset access, resource guard, boxes and GT labelling of tracklets."""
import collections
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "..", "dataset", "AICity22_Track1_MTMC_Tracking")
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "cache")
SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation", "S06": "test"}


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


def iter_frames(path, start=1, end=None):
    """Yield (1-based frame index, BGR frame) sequentially."""
    cap = cv2.VideoCapture(path)
    if start > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    idx = start
    while end is None or idx <= end:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
    cap.release()


# ── resources / output ──────────────────────────────────────────────────────────────────────────────────────────
def gpu_guard(fraction=0.8):
    """Cap the CUDA memory of this process, so that running out of memory raises inside PyTorch instead of spilling into
    shared system memory."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def save_json(obj, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


# ── boxes / GT labelling ────────────────────────────────────────────────────────────────────────────────────────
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


def gt_labels(tracklets, gt, iou_thr=0.3):
    """GT vehicle id of each tracklet (evaluation only): majority id of per-frame Hungarian matches with IoU >= iou_thr,
    kept if it covers at least max(3, 50 %) of the tracklet frames inside that id's annotated span. The GT boxes are
    padded (about twice the area of a tight box), hence IoU 0.3.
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
