"""CityFlowV2 access: scenarios and cameras, videos, ROI masks, GT boxes and synchronized time.

Synchronized time of a frame (seconds within its scenario): offset of the camera in cam_timestamp/<scenario>.txt (start
time of the video) + (frame - 1) / fps, with 1-based frame numbers as in gt.txt. Times are comparable only within one
scenario.
"""
import glob
import os

import cv2
import numpy as np

SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation", "S06": "test"}


def cam_dir(root, scen, cam):
    return os.path.join(root, SPLIT_OF[scen], scen, cam)


def cameras(root, scen):
    found = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, SPLIT_OF[scen], scen, "c*")))
    if not found:
        raise FileNotFoundError(f"no cameras of {scen} under {root}")
    return found


def video_path(root, scen, cam):
    return os.path.join(cam_dir(root, scen, cam), "vdo.avi")


def video_info(root, scen, cam):
    """fps, frame count and frame size from the video header."""
    path = video_path(root, scen, cam)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    info = dict(fps=float(cap.get(cv2.CAP_PROP_FPS)), frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    if info["fps"] <= 0:
        raise ValueError(f"no frame rate in the header of {path}")
    return info


def time_offsets(root, scen):
    """{camera: start time of its video in seconds} from cam_timestamp/<scenario>.txt"""
    with open(os.path.join(root, "cam_timestamp", f"{scen}.txt")) as f:
        return {cam: float(t) for cam, t in (line.split() for line in f if line.strip())}


def expected_frames(root, scen, cam, header_count):
    """Frames a full decode of the video must yield: the header count, or the count listed in
    cam_framenum/<scenario>.txt if that is smaller (S06 lists 2000 frames for videos that decode 2001)."""
    path = os.path.join(root, "cam_framenum", f"{scen}.txt")
    listed = {}
    if os.path.exists(path):
        with open(path) as f:
            listed = {c: int(n) for c, n in (line.split() for line in f if line.strip())}
    return min(header_count, listed.get(cam, header_count))


def sync_time(frame, fps, offset):
    """Synchronized time (seconds within the scenario) of a 1-based frame number."""
    return offset + (frame - 1) / fps


def load_roi(root, scen, cam):
    path = os.path.join(cam_dir(root, scen, cam), "roi.jpg")
    roi = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if roi is None:
        raise FileNotFoundError(f"ROI mask {path} is missing or unreadable")
    return roi > 127


def load_gt(root, scen, cam):
    """GT rows [frame (1-based), id, x, y, w, h]. Only vehicles seen by two or more cameras are annotated."""
    path = os.path.join(cam_dir(root, scen, cam), "gt", "gt.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no GT for {scen} {cam} ({path})")
    return np.loadtxt(path, delimiter=",", ndmin=2)[:, :6].astype(np.float64)


def iter_frames(path, start=1, end=None):
    """Yield (1-based frame number, BGR frame) sequentially from start to end (inclusive) or the end of the video.
    Stops early if decoding fails; callers check the last frame they received."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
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
