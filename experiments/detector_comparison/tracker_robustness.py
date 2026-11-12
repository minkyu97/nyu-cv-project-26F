"""Compare track ID recovery when cached YOLO26x detections disappear for several frames."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import iou_matrix, masked_idf1, track_detections
from reproduce import SUBSET, sha256

GAPS = (5, 15, 30, 45)
LOOKAHEAD = 3
TRACKERS = {
    "botsort": dict(tracker_name="botsort"),
    "botsort-buffer60": dict(tracker_name="botsort", track_buffer=60),
    "tracktrack": dict(tracker_name="tracktrack"),
}
BOOSTTRACK_REVISION = "fb5bfc3a8f067476565e753b3a73df4d757c9d03"


def group_frames(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row[0])].append(row)
    return {frame: np.array(items) for frame, items in grouped.items()}


def replay(detections, frames, config):
    if config["tracker_name"] != "boosttrack++":
        return track_detections(detections, frames, **config)

    from default_settings import GeneralSettings
    from tracker.boost_track import BoostTrack, KalmanBoxTracker

    GeneralSettings.values.update(use_embedding=False, use_ecc=False)
    KalmanBoxTracker.count = 0
    tracker = BoostTrack()
    by_frame = group_frames(detections)
    # The upstream tracker reads these shapes to rescale the boxes. Cached boxes
    # already use original pixel coordinates, so the scale must be exactly 1.
    tensor_shape = np.empty((1, 3, 1, 1))
    image_shape = np.empty((1, 1, 3))
    rows = []
    for frame in range(1, frames + 1):
        boxes = by_frame.get(frame, np.empty((0, 7)))[:, 1:6].copy()
        boxes[:, 2:4] += boxes[:, :2]
        tracked = tracker.update(boxes, tensor_shape, image_shape, tag="")
        rows.extend([frame, tid, x0, y0, x1 - x0, y1 - y0, score, -1]
                    for x0, y0, x1, y1, tid, score in tracked)
    return np.array(rows, float).reshape(-1, 8)


def match_ids(actual, predicted, frame):
    gt = actual.get(frame, np.empty((0, 6)))
    track = predicted.get(frame, np.empty((0, 8)))
    ious = iou_matrix(gt[:, 2:6], track[:, 2:6])
    left, right = linear_sum_assignment(np.where(ious >= 0.3, -ious, 1e6))
    return {int(gt[i, 1]): int(track[j, 1]) for i, j in zip(left, right) if ious[i, j] >= 0.3}


def eligible_windows(gt, frames):
    # The same windows and GT identities are used for all methods and all durations.
    visible = {frame: set(items[:, 1].astype(int)) for frame, items in gt.items()}
    windows = {}
    for start in range(100, frames - max(GAPS) - LOOKAHEAD + 2, 100):
        ids = set.intersection(*(visible.get(frame, set())
                                 for frame in range(start - 1, start + max(GAPS) + LOOKAHEAD)))
        if ids:
            windows[start] = sorted(ids)
    return windows


def evaluate_gaps(boxes, actual, frames, windows, config):
    output = {}
    for gap in GAPS:
        counts = Counter(same_id=0, different_id=0, missing_after=0, missing_before=0)
        if not windows:
            output[gap] = dict(counts)
            continue
        keep = np.ones(len(boxes), dtype=bool)
        for start in windows:
            keep &= (boxes[:, 0] < start) | (boxes[:, 0] >= start + gap)
        tracked = group_frames(replay(boxes[keep], frames, config))
        for start, ids in windows.items():
            before = match_ids(actual, tracked, start - 1)
            restored = {}
            for frame in range(start + gap, start + gap + LOOKAHEAD):
                for gid, tid in match_ids(actual, tracked, frame).items():
                    restored.setdefault(gid, tid)
            for gid in ids:
                if gid not in before:
                    counts["missing_before"] += 1
                elif gid not in restored:
                    counts["missing_after"] += 1
                elif restored[gid] == before[gid]:
                    counts["same_id"] += 1
                else:
                    counts["different_id"] += 1
        output[gap] = dict(counts)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Detector runner cache containing YOLO26x boxes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--boosttrack-dir", type=Path, help="Pinned BoostTrack checkout with the box-only patch applied")
    args = parser.parse_args()
    trackers = TRACKERS.copy()
    if args.boosttrack_dir:
        revision = subprocess.check_output(
            ["git", "-C", args.boosttrack_dir, "rev-parse", "HEAD"], text=True).strip()
        if revision != BOOSTTRACK_REVISION:
            parser.error(f"BoostTrack checkout must be at {BOOSTTRACK_REVISION}")
        sys.path.insert(0, str(args.boosttrack_dir.resolve()))
        trackers["boosttrack++"] = dict(tracker_name="boosttrack++", upstream_revision=revision,
                                       max_age=30, det_thresh=0.6, min_hits=3, reid=False, cmc=False)
    frames_total = sum(frames * len(cameras) for frames, cameras in SUBSET.values())
    report = dict(platform=platform.platform(), frames=frames_total, gaps_frames=GAPS,
                  return_within_frames=LOOKAHEAD, match_iou=0.3, detector="yolo26x",
                  methods={}, detection_sha256={})
    for name, config in trackers.items():
        # Exclude lazy tracker imports from the clean replay timing.
        replay(np.empty((0, 7), np.float32), 1, config)
        scenes = {}
        for scene, (frames, cameras) in SUBSET.items():
            rows = {}
            for camera in cameras:
                file, = (args.cache / "detections").glob(f"*/yolo26x/{scene}/{scene}_{camera}.npy")
                boxes = np.load(file, allow_pickle=False)
                gt = np.loadtxt(args.dataset / "validation" / scene / camera / "gt" / "gt.txt",
                                delimiter=",", ndmin=2)[:, :6]
                gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= frames)]
                actual = group_frames(gt)
                windows = eligible_windows(actual, frames)
                start = perf_counter()
                clean = replay(boxes, frames, config)
                elapsed = perf_counter() - start
                rows[camera] = dict(idf1=masked_idf1(clean, gt), tracking_seconds=elapsed,
                                    eligible=sum(map(len, windows.values())),
                                    gaps=evaluate_gaps(boxes, actual, frames, windows, config))
                report["detection_sha256"][f"{scene}/{camera}"] = sha256(file)
            scenes[scene] = dict(idf1=float(np.mean([row["idf1"] for row in rows.values()])), cameras=rows)
            print(name, scene, scenes[scene]["idf1"], flush=True)
        totals = {}
        for gap in GAPS:
            rows = [cam["gaps"][gap] for scene in scenes.values() for cam in scene["cameras"].values()]
            totals[gap] = {key: sum(row[key] for row in rows) for key in rows[0]}
        seconds = sum(cam["tracking_seconds"] for scene in scenes.values() for cam in scene["cameras"].values())
        report["methods"][name] = dict(config=config, scenes=scenes, gaps=totals,
                                       tracking_ms_per_frame=seconds * 1000 / frames_total)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
