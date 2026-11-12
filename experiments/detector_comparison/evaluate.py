"""Run BoT-SORT on cached detections and score tracks against CityFlow annotations."""

from collections import defaultdict

import motmetrics as mm
import numpy as np


class Dets:
    """Adapt cached xywh boxes to the array interface BoT-SORT expects."""

    def __init__(self, tlwh, conf, cls):
        self.tlwh, self.conf, self.cls = tlwh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return Dets(self.tlwh[index], self.conf[index], self.cls[index])

    @property
    def xywh(self):
        return np.c_[self.tlwh[:, :2] + self.tlwh[:, 2:] / 2, self.tlwh[:, 2:]]

    @property
    def xyxy(self):
        return np.c_[self.tlwh[:, :2], self.tlwh[:, :2] + self.tlwh[:, 2:]]


def per_frame_nms(detections, iou=0.6):
    """Apply the reference class-agnostic NMS to DETR boxes in each frame."""
    import torch
    from torchvision.ops import nms

    keep = []
    for frame in np.unique(detections[:, 0]):
        indices = np.where(detections[:, 0] == frame)[0]
        xy = detections[indices, 1:3]
        boxes = torch.tensor(np.c_[xy, xy + detections[indices, 3:5]], dtype=torch.float32)
        scores = torch.tensor(detections[indices, 5], dtype=torch.float32)
        keep.extend(indices[nms(boxes, scores, iou).numpy()].tolist())
    return detections[np.sort(keep)]


def soft_nms(detections, sigma):
    """Apply Gaussian score decay within each frame and retain BoT-SORT inputs."""
    softened = detections.copy()
    order = np.argsort(softened[:, 0], kind="stable")
    boundaries = np.flatnonzero(np.diff(softened[order, 0])) + 1
    scores = softened[:, 5]
    for indices in np.split(order, boundaries):
        active = indices[scores[indices] >= 0.10]
        while len(active) > 1:
            highest = int(np.argmax(scores[active]))
            best = active[highest]
            rest = np.delete(active, highest)
            overlap = iou_matrix(softened[best:best + 1, 1:5], softened[rest, 1:5])[0]
            scores[rest] *= np.exp(-(overlap ** 2) / sigma)
            active = rest[scores[rest] >= 0.10]
    return softened[scores >= 0.10]


def suppress(detections, nms_iou=0.6, soft_sigma=None):
    return per_frame_nms(detections, nms_iou) if soft_sigma is None else soft_nms(detections, soft_sigma)


def track_detections(detections, frames, *, new_track_thresh=None):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    # Reset BoT-SORT for each camera and advance it even on frames without detections.
    config = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml")))
    if new_track_thresh is not None:
        config.new_track_thresh = new_track_thresh
    tracker = TRACKER_MAP[config.tracker_type](args=config)
    by_frame = defaultdict(list)
    for row in detections:
        by_frame[int(row[0])].append(row[1:])
    rows = []
    for frame in range(1, frames + 1):
        boxes = np.asarray(by_frame.get(frame, []), np.float32).reshape(-1, 6)
        tracked = np.asarray(tracker.update(Dets(boxes[:, :4], boxes[:, 4], boxes[:, 5]), img=None)).reshape(-1, 8)
        rows.extend([frame, tid, x0, y0, x1 - x0, y1 - y0, score, cls]
                    for x0, y0, x1, y1, tid, score, cls, _ in tracked)
    return np.array(rows, float).reshape(-1, 8)


def iou_matrix(a, b):
    """Compute pairwise IoU between top-left xywh boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None, :]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    intersection = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def detection_recall(detections, ground_truth):
    above_threshold = detections[detections[:, 5] >= 0.25]
    by_frame = defaultdict(list)
    for row in above_threshold:
        by_frame[int(row[0])].append(row[1:5])
    hits = []
    for row in ground_truth:
        boxes = by_frame[int(row[0])]
        hits.append(bool(boxes) and iou_matrix(row[None, 2:6], boxes).max() >= 0.3)
    return float(np.mean(hits)), len(above_threshold)


def masked_accumulator(tracks, ground_truth):
    # CityFlow annotates a subset of vehicles. Mask unmatched predicted boxes before scoring IDF1.
    accumulator = mm.MOTAccumulator(auto_id=False)
    actual, predicted = defaultdict(list), defaultdict(list)
    for row in ground_truth[ground_truth[:, 0] >= 1]:
        actual[int(row[0])].append(row)
    for row in tracks:
        predicted[int(row[0])].append(row[:6])
    for frame in sorted(actual.keys() | predicted.keys()):
        gt = np.array(actual.get(frame, []), float).reshape(-1, 6)
        pred = np.array(predicted.get(frame, []), float).reshape(-1, 6)
        ious = iou_matrix(gt[:, 2:6], pred[:, 2:6])
        keep = ious.max(axis=0) >= 0.3 if len(gt) else np.zeros(len(pred), dtype=bool)
        distances = np.where(ious[:, keep] >= 0.3, 1 - ious[:, keep], np.nan)
        accumulator.update(gt[:, 1].astype(int).tolist(), pred[keep, 1].astype(int).tolist(), distances, frameid=frame)
    return accumulator


def masked_idf1(tracks, ground_truth):
    result = mm.metrics.create().compute(masked_accumulator(tracks, ground_truth), metrics=["idf1"], name="x")
    return float(result["idf1"].iloc[0])


def evaluate_camera(dataset, scene, camera, cache, frames, use_nms, *,
                    nms_iou=0.6, soft_sigma=None, new_track_thresh=None):
    path = dataset / "validation" / scene / camera / "gt" / "gt.txt"
    gt = np.loadtxt(path, delimiter=",", ndmin=2)[:, :6].astype(np.float64)
    gt = gt[gt[:, 0] <= frames]
    if not len(gt):
        raise ValueError(f"{scene}/{camera}: no ground truth in frames 1–{frames}")
    detections = np.load(cache / f"{scene}_{camera}.npy")
    detections = detections[detections[:, 0] <= frames]
    if use_nms:
        detections = suppress(detections, nms_iou, soft_sigma)
    recall, count = detection_recall(detections, gt)
    tracks = track_detections(detections, frames, new_track_thresh=new_track_thresh)
    return {
        "det_recall@0.25": recall,
        # The annotated-frame rate is included for comparison with the original report.
        "dets_per_frame@0.25": count / len(np.unique(gt[:, 0])),
        "dets_per_video_frame@0.25": count / frames,
        "botsort/idf1": masked_idf1(tracks, gt),
    }
