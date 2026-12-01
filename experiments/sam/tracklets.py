"""Reference pipeline pieces for the SAM PoC: YOLO26x + ByteTrack tracking, tracklet filtering, crops and a generic
SigLIP2-B image embedding (no fine-tuning), so that SAM-based and YOLO-based tracklets can be compared with the same tools (Tests 1-4)."""
import collections
import os

import cv2
import numpy as np

from common import ROOT, Timer, iter_frames

COCO_VEHICLES = [2, 5, 7]  # car, bus, truck


# ── YOLO + ByteTrack ────────────────────────────────────────────────────────────────────────────────────────────
class _Dets:
    """Minimal stand-in for ultralytics Boxes (numpy) as read by the ultralytics trackers."""

    def __init__(self, tlwh, conf, cls):
        self.tlwh, self.conf, self.cls = tlwh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.tlwh[i], self.conf[i], self.cls[i])

    @property
    def xywh(self):
        return np.c_[self.tlwh[:, :2] + self.tlwh[:, 2:] / 2, self.tlwh[:, 2:]]

    @property
    def xyxy(self):
        return np.c_[self.tlwh[:, :2], self.tlwh[:, :2] + self.tlwh[:, 2:]]


def make_tracker(name="bytetrack"):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{name}.yaml")))
    return TRACKER_MAP[cfg.tracker_type](args=cfg)


def load_yolo(weights="yolo26x.pt"):
    from ultralytics import YOLO

    local = os.path.join(ROOT, "weights", weights)  # downloaded by ultralytics on first use otherwise
    return YOLO(local if os.path.exists(local) else weights)


def yolo_track(model, video, start=1, end=None, imgsz=640, conf=0.1, tracker="bytetrack", bs=8, warmup=30):
    """Detect (car / bus / truck, score >= conf, fp16) and track frames [start, end] of a video.
    -> (rows [frame, id, x, y, w, h, score, cls], stats with fps over the frames after `warmup`, decoding included)"""
    import time

    trk = make_tracker(tracker)
    rows, buf, n, t_warm = [], [], 0, None

    def flush():
        nonlocal n, t_warm
        res = model.predict([b[1] for b in buf], imgsz=imgsz, conf=conf, classes=COCO_VEHICLES, half=True, verbose=False)
        for (f, _), r in zip(buf, res):
            xyxy = r.boxes.xyxy.cpu().numpy()
            d = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].astype(np.float32)
            out = np.asarray(trk.update(_Dets(d[:, :4], d[:, 4], d[:, 5]), img=None)).reshape(-1, 8)
            rows.extend([f, tid, x0, y0, x1 - x0, y1 - y0, s, c] for x0, y0, x1, y1, tid, s, c, _ in out)
            n += 1
            if n == warmup:
                t_warm = time.time()
        buf.clear()

    with Timer() as t:
        for f, frame in iter_frames(video, start, end):
            buf.append((f, frame))
            if len(buf) == bs:
                flush()
        if buf:
            flush()
    warm_n = n - warmup
    fps_warm = warm_n / (time.time() - t_warm) if t_warm and warm_n > 0 else float("nan")
    return np.array(rows, float).reshape(-1, 8), dict(frames=n, seconds=t.dt, fps=n / t.dt, fps_after_warmup=fps_warm)


# ── tracklets → crops → embeddings ──────────────────────────────────────────────────────────────────────────────
def filter_tracklets(tracks, roi=None, min_len=10, min_move=0.75):
    """Drop short, static (parked) and outside-ROI tracklets. tracks: rows [frame, id, x, y, w, h, ...] -> {tid: rows}"""
    keep = {}
    for tid in np.unique(tracks[:, 1]) if len(tracks) else []:
        t = tracks[tracks[:, 1] == tid]
        if len(t) < min_len:
            continue
        if roi is not None:
            H, W = roi.shape
            bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
            by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
            if roi[by, bx].mean() < 0.5:
                continue
        c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
        if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
            continue
        keep[int(tid)] = t[np.argsort(t[:, 0])]
    return keep


def crop(frame, box, pad=0.05, max_side=320):
    H, W = frame.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, x - pad * w)), int(max(0, y - pad * h))
    x1, y1 = int(min(W, x + w * (1 + pad))), int(min(H, y + h * (1 + pad)))
    c = frame[y0:y1, x0:x1]
    s = max_side / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return c


def sample_crops(video, tracklets, k=5):
    """k evenly spaced crops per tracklet (one more pass over the video) -> {tid: [(frame, box xywh, BGR crop)]}"""
    want = collections.defaultdict(list)
    for tid, t in tracklets.items():
        sel = t if len(t) <= k else t[np.linspace(0, len(t) - 1, k).round().astype(int)]
        for r in sel:
            want[int(r[0])].append((tid, r[2:6]))
    out = collections.defaultdict(list)
    if want:
        for f, frame in iter_frames(video, min(want), max(want)):
            for tid, b in want.get(f, []):
                out[tid].append((f, [float(v) for v in b], crop(frame, b)))
    return out


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def siglip2_embedder(repo="google/siglip2-base-patch16-256", dev="cuda"):
    """Generic SigLIP2-B image embedding (no Re-ID training): fn(list of BGR crops) -> L2-normalised (N, 768)."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(repo).to(dev, torch.float16).eval()
    size = 256

    @torch.inference_mode()
    def embed(crops_bgr, bs=64):
        out = []
        for i in range(0, len(crops_bgr), bs):
            arr = np.stack([cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_CUBIC)
                            for c in crops_bgr[i:i + bs]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((arr - 0.5) / 0.5).transpose(0, 3, 1, 2).copy()).to(dev, torch.float16)
            e = model.get_image_features(pixel_values=x)
            e = e.pooler_output if hasattr(e, "pooler_output") else e
            out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)
    return embed


def tracklet_embeddings(video, tracklets, embed, k=5):
    """Box-area weighted mean of the embeddings of k crops per tracklet -> (tids, (N, D) embeddings, best crops)"""
    crops = sample_crops(video, tracklets, k)
    tids, emb, best = [], [], []
    for tid, cs in crops.items():
        E = embed([c for _, _, c in cs])
        area = np.array([b[2] * b[3] for _, b, _ in cs])
        tids.append(tid)
        emb.append(l2n((E * (area / area.sum())[:, None]).sum(0)))
        best.append(cs[int(np.argmax(area))][2])
    if not tids:  # reshape(0, -1) is an error for an empty array; keep the embedding dimension
        return tids, np.zeros((0, embed([]).shape[1]), np.float32), best
    return tids, np.array(emb, np.float32).reshape(len(tids), -1), best
