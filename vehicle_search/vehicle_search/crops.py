"""Candidate crops of the tracklets of one camera, the thumbnail of each sighting, and the selection and aggregation of
the candidate embeddings into one sighting embedding.

Candidates: up to `candidates` frames per tracklet, evenly spaced over its rows. Thumbnail: the crop of the tracklet's
largest box over all its frames. Each crop gets a context margin of `margin` x the box size on every side, is clipped to
the frame, skipped if a side is below 8 px, downscaled to a longest side of at most `max_side` px (INTER_AREA) and stored
as JPEG (quality 92).
"""
import cv2
import numpy as np

from . import cache, dataset

VERSION = 1  # part of the crops cache key (with MIN_SIDE and JPEG_QUALITY): bump when the crop logic changes
MIN_SIDE, JPEG_QUALITY = 8, 92
CANDIDATE, THUMBNAIL = 0, 1


def evenly(rows, k):
    return rows if len(rows) <= k else rows[np.linspace(0, len(rows) - 1, k).round().astype(int)]


def crop(frame, box, margin, max_side):
    """BGR crop of an xywh box with a margin, or None if a side is below MIN_SIDE px."""
    H, W = frame.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, x - margin * w)), int(max(0, y - margin * h))
    x1, y1 = int(min(W, x + w * (1 + margin))), int(min(H, y + h * (1 + margin)))
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    c = frame[y0:y1, x0:x1]
    s = max_side / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return c


def extract_camera(video, tracklets, candidates, margin, max_side):
    """tracklets: {tid: rows [frame, id, x, y, w, h, ...] sorted by frame}
    -> arrays tid, frame, box (xywh), kind (CANDIDATE / THUMBNAIL), jpeg (concatenated bytes) and offsets (n + 1);
    records in increasing (tid, kind, frame)"""
    want = {}  # frame -> [(tid, box, kind)]
    for tid, rows in tracklets.items():
        for r in evenly(rows, candidates):
            want.setdefault(int(r[0]), []).append((tid, r[2:6], CANDIDATE))
        q = rows[int(np.argmax(rows[:, 4] * rows[:, 5]))]
        want.setdefault(int(q[0]), []).append((tid, q[2:6], THUMBNAIL))
    recs, last = [], 0
    if want:
        for f, frame in dataset.iter_frames(video, min(want), max(want)):
            last = f
            for tid, box, kind in want.get(f, []):
                c = crop(frame, box, margin, max_side)
                if c is not None:
                    recs.append((tid, kind, f, box, cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()))
        if last < max(want):
            raise RuntimeError(f"decoding of {video} stopped at frame {last}, before the last wanted frame {max(want)}")
    recs.sort(key=lambda r: r[:3])
    sizes = [len(r[4]) for r in recs]
    return dict(tid=np.array([r[0] for r in recs], np.int64), kind=np.array([r[1] for r in recs], np.int8),
                frame=np.array([r[2] for r in recs], np.int64), box=np.array([r[3] for r in recs], np.float64).reshape(-1, 4),
                jpeg=np.frombuffer(b"".join(r[4] for r in recs), np.uint8), offsets=np.r_[0, np.cumsum(sizes)].astype(np.int64))


def jpeg_bytes(crops, i):
    return crops["jpeg"][crops["offsets"][i]:crops["offsets"][i + 1]].tobytes()


def decode_rgb(crops, i):
    return cv2.cvtColor(cv2.imdecode(crops["jpeg"][crops["offsets"][i]:crops["offsets"][i + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def select(area, method, k):
    """Indices of k of the candidates (area: one value per candidate, candidates in frame order). `largest`: the k largest
    boxes, by decreasing area (ties in frame order); `uniform`: k evenly spaced candidates, in frame order. All
    candidates, in frame order, if k >= their number."""
    n = len(area)
    if k >= n:
        return np.arange(n)
    if method == "largest":
        return np.argsort(-np.asarray(area), kind="stable")[:k]
    if method == "uniform":
        return ((np.arange(k) + 0.5) * n / k).astype(int)
    raise ValueError(method)


def aggregate(E, area, method):
    """L2-normalised mean of the embeddings E (k, D): weighted by box `area`, or the plain `mean`."""
    if method not in ("area", "mean"):
        raise ValueError(method)
    w = np.asarray(area, np.float64) if method == "area" else np.ones(len(E))
    v = (E * (w / w.sum())[:, None]).sum(0)
    return v / max(np.linalg.norm(v), 1e-12)


def run_job(job):
    """Process-pool job: (video, tracklet file, output file, candidates, margin, max_side) -> (tracklets, records).
    Reads the cached tracklet rows and writes the crops of one camera atomically."""
    video, src, dst, candidates, margin, max_side = job
    with np.load(src) as z:
        rows = z["rows"]
    trs = {int(t): rows[rows[:, 1] == t] for t in np.unique(rows[:, 1])}
    out = extract_camera(video, trs, candidates, margin, max_side)
    cache.write_npz(dst, **out)
    return len(trs), len(out["tid"])
