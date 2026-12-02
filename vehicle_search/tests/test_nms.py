"""Class-agnostic NMS of the detections before tracking."""
import numpy as np

from vehicle_search.track import apply_nms, nms


def test_nms_drops_overlapping_lower_score():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]], float)
    scores = np.array([0.5, 0.9, 0.3])
    assert nms(boxes, scores, 0.5).tolist() == [1, 2]  # box 0 overlaps box 1 (IoU 0.68)


def test_nms_threshold_is_exclusive_and_class_agnostic():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 10, 10]], float)  # IoU = 50 / 150 = 1 / 3
    scores = np.array([0.9, 0.8])
    assert nms(boxes, scores, 1 / 3 + 1e-9).tolist() == [0, 1]
    assert nms(boxes, scores, 0.3).tolist() == [0]


def test_apply_nms_per_frame_keeps_row_order():
    # rows [frame, x, y, w, h, score, cls]; the same box in two classes on frame 1, a far box on frame 1, one box on frame 2
    d = np.array([[1, 0, 0, 10, 10, 0.6, 2], [1, 0, 0, 10, 10, 0.8, 7], [1, 40, 40, 5, 5, 0.2, 2], [2, 0, 0, 10, 10, 0.4, 2]], np.float32)
    out = apply_nms(d, 0.7)
    assert out.tolist() == d[[1, 2, 3]].tolist()
