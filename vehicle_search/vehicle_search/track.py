"""Tracking per camera: optional class-agnostic NMS of the cached detections, then an ultralytics tracker fed the boxes
frame by frame with img=None (static cameras: no motion compensation, no appearance features). A new tracker is created
for every camera, so track ids restart at 1.

Output rows [frame, track id, x, y, w, h, score, cls] (float64); boxes are the tracker's (Kalman-filtered) boxes.
"""
import numpy as np

VERSION = 1  # part of the tracks cache key: bump when the logic of this stage changes
TRACKERS = ("bytetrack", "botsort", "fasttrack", "tracktrack")


def resolve(section):
    """Tracker settings: the ultralytics YAML of that name with the overrides applied."""
    import ultralytics
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    name, overrides = section["name"], dict(section.get("overrides", {}))
    if name not in TRACKERS:
        raise ValueError(f"unknown tracker {name!r}; available: {', '.join(TRACKERS)}")
    params = YAML.load(check_yaml(f"{name}.yaml"))
    unknown = set(overrides) - set(params)
    if unknown:
        raise ValueError(f"unknown {name} settings: {', '.join(sorted(unknown))}")
    params.update(overrides)
    if params.get("with_reid"):
        raise ValueError("with_reid needs image crops; cached boxes are tracked without appearance features")
    return dict(name=name, overrides=overrides, params=params, ultralytics=ultralytics.__version__)


def nms(boxes, scores, iou):
    """Class-agnostic greedy NMS of xywh boxes: a box is dropped if its IoU with a kept higher-scoring box exceeds iou.
    -> indices of the kept boxes, highest score first."""
    order = np.argsort(-scores, kind="stable")
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        iw = np.clip(np.minimum(x1[i], x1[rest]) - np.maximum(x0[i], x0[rest]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[rest]) - np.maximum(y0[i], y0[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-9) <= iou]
    return np.array(keep, int)


def apply_nms(dets, iou):
    """Per-frame NMS of detection rows [frame, x, y, w, h, score, cls]; row order is kept."""
    keep = []
    for f in np.unique(dets[:, 0]):
        idx = np.where(dets[:, 0] == f)[0]
        keep.extend(idx[nms(dets[idx, 1:5], dets[idx, 5], iou)])
    return dets[np.sort(np.array(keep, int))]


class _Dets:
    """Minimal stand-in for ultralytics Boxes (numpy), as read by the ultralytics trackers."""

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


def track_camera(dets, frame_range, tracker, nms_cfg):
    """dets: rows [frame, x, y, w, h, score, cls] (float32); every frame of frame_range is fed, empty or not."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import IterableSimpleNamespace

    if nms_cfg["enabled"] and len(dets):
        dets = apply_nms(dets, nms_cfg["iou"])
    params = IterableSimpleNamespace(**tracker["params"])
    trk = TRACKER_MAP[params.tracker_type](args=params)
    order = np.argsort(dets[:, 0], kind="stable")
    dets = dets[order]
    bounds = np.searchsorted(dets[:, 0], np.arange(frame_range[0], frame_range[1] + 2))
    rows = []
    for i, f in enumerate(range(frame_range[0], frame_range[1] + 1)):
        d = dets[bounds[i]:bounds[i + 1], 1:]
        out = np.asarray(trk.update(_Dets(d[:, :4], d[:, 4], d[:, 5]), img=None)).reshape(-1, 8)
        rows.extend([f, tid, x0, y0, x1 - x0, y1 - y0, s, c] for x0, y0, x1, y1, tid, s, c, _ in out)
    return np.array(rows, float).reshape(-1, 8)
