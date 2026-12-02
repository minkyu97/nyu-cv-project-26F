"""Truncated or unreadable videos must fail instead of producing a partial result that would be cached, and invalid
frame ranges are rejected. Uses a small synthetic MJPG video."""
import cv2
import numpy as np
import pytest

from vehicle_search import dataset
from vehicle_search.crops import extract_camera
from vehicle_search.detect import detect_camera


@pytest.fixture
def video(tmp_path):
    path = str(tmp_path / "vdo.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(12):
        w.write(np.full((48, 64, 3), 10 * i, np.uint8))
    w.release()
    return path


def no_boxes(frames):
    return [np.zeros((0, 6), np.float32) for _ in frames]


def test_unreadable_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="cannot open video"):
        list(dataset.iter_frames(str(tmp_path / "missing.avi")))


def test_detection_must_reach_the_expected_last_frame(video):
    assert detect_camera(no_boxes, video, 12)[1] == (1, 12)
    assert detect_camera(no_boxes, video, 12, frames=(5, 30))[1] == (5, 12)  # range beyond the video: up to its end
    with pytest.raises(RuntimeError, match="stopped at frame 12, expected frames 1-15"):
        detect_camera(no_boxes, video, 15)
    with pytest.raises(RuntimeError, match="stopped at frame 12, expected frames 5-14"):
        detect_camera(no_boxes, video, 15, frames=(5, 14))


def test_invalid_frame_ranges_are_rejected(video):
    for frames in ((0, 10), (-3, 5), (10, 5)):
        with pytest.raises(ValueError, match="invalid frame range"):
            detect_camera(no_boxes, video, 12, frames=frames)
    with pytest.raises(ValueError, match="frame range 13-20 starts after the last frame"):
        detect_camera(no_boxes, video, 12, frames=(13, 20))
    for expected in (0, -1):  # whole-video run with an impossible frame count: a clear error, not a TypeError
        with pytest.raises(ValueError, match="expected frame count of x.avi must be at least 1"):
            detect_camera(None, "x.avi", expected)


def test_crop_extraction_must_reach_the_last_wanted_frame(video):
    rows = np.array([[f, 1, 10, 10, 20, 20, 0.9, 2] for f in range(1, 13)], float)
    out = extract_camera(video, {1: rows}, 5, 0.05, 512)
    assert out["frame"].tolist() == [1, 4, 7, 9, 12, 1]  # 5 candidates, then the thumbnail (first largest box)
    beyond = np.vstack([rows, [14, 1, 10, 10, 20, 20, 0.9, 2]])
    with pytest.raises(RuntimeError, match="stopped at frame 12, before the last wanted frame 14"):
        extract_camera(video, {1: beyond}, 5, 0.05, 512)


def test_missing_or_unreadable_roi(tmp_path):
    cam = tmp_path / "validation" / "S02" / "c006"
    cam.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ROI mask .* is missing or unreadable"):
        dataset.load_roi(str(tmp_path), "S02", "c006")
    (cam / "roi.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(FileNotFoundError, match="missing or unreadable"):
        dataset.load_roi(str(tmp_path), "S02", "c006")
