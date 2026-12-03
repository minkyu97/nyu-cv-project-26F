"""Compare GT-localization coverage on the archived CityFlow detector outputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import iou_matrix, per_frame_nms
from reproduce import SUBSET, sha256

THRESHOLDS = (0.30, 0.50, 0.75)


def audit(boxes, gt):
    # CityFlow labels only selected vehicles. Measure coverage of those labels;
    # precision/AP would require exhaustive annotations of the other vehicles.
    by_frame = defaultdict(list)
    for row in boxes[boxes[:, 5] >= 0.25]:
        by_frame[int(row[0])].append(row[1:5])
    counts = defaultdict(int)
    sums = defaultdict(float)
    samples = defaultdict(int)
    previous = {}
    truth_by_frame = defaultdict(list)
    for row in gt:
        truth_by_frame[int(row[0])].append(row)
    for frame in sorted(truth_by_frame):
        truth = np.asarray(truth_by_frame[frame])
        observed = np.asarray(by_frame[frame]).reshape(-1, 4)
        overlaps = iou_matrix(truth[:, 2:6], observed)
        sizes = np.where(truth[:, 4] * truth[:, 5] < 96**2, "small", "large")
        for group in ("all", "small", "large"):
            counts[f"{group}/total"] += int(len(truth) if group == "all" else (sizes == group).sum())
        for threshold in THRESHOLDS:
            # Maximize the number of valid matches first; break ties by IoU.
            left, right = linear_sum_assignment(-np.where(overlaps >= threshold, len(truth) + overlaps, 0))
            matches = [(i, j) for i, j in zip(left, right) if overlaps[i, j] >= threshold]
            for i, j in matches:
                counts[f"all/hits_{threshold:.2f}"] += 1
                counts[f"{sizes[i]}/hits_{threshold:.2f}"] += 1
                if threshold == 0.50:
                    # Measure changes in center error after subtracting GT motion.
                    g = truth[i, 2:6]
                    p = observed[j]
                    residual = ((p[:2] + p[2:] / 2) - (g[:2] + g[2:] / 2)) / np.linalg.norm(g[2:])
                    identity = int(truth[i, 1])
                    last = previous.get(identity)
                    if last is not None and last[0] == frame - 1:
                        sums["center_jitter"] += float(np.linalg.norm(residual - last[1]))
                        samples["center_jitter"] += 1
                    previous[identity] = (frame, residual)
                    sums["matched_iou"] += float(overlaps[i, j])
                    samples["matched_iou"] += 1
                    sums["box_area_ratio"] += float(np.prod(p[2:]) / np.prod(g[2:]))
                    samples["box_area_ratio"] += 1
    result = dict(counts)
    result.update(
        {
            f"{group}/hits_{threshold:.2f}": counts[f"{group}/hits_{threshold:.2f}"]
            for group in ("all", "small", "large")
            for threshold in THRESHOLDS
        }
    )
    return dict(counts=result, sums=dict(sums), samples=dict(samples))


def aggregate(rows):
    out = {}
    for group in ("all", "small", "large"):
        total = sum(row["counts"].get(f"{group}/total", 0) for row in rows)
        out[group] = dict(
            total=total,
            recall={
                f"{t:.2f}": sum(row["counts"][f"{group}/hits_{t:.2f}"] for row in rows) / total if total else None
                for t in THRESHOLDS
            },
        )
    for key in ("matched_iou", "center_jitter", "box_area_ratio"):
        count = sum(row["samples"].get(key, 0) for row in rows)
        out[key] = dict(n=count, mean=sum(row["sums"].get(key, 0) for row in rows) / count if count else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = dict(
        protocol="GT-observation-weighted, one-to-one maximum-cardinality matching, confidence >= 0.25; small area < 96^2 px; center jitter on consecutive GT matches at IoU >= 0.50; area ratio = predicted area / GT area, for IoU >= 0.50 matches",
        models={},
        detection_sha256={},
    )
    for model in ("yolo26x", "yolo26m", "rtdetrv2-r50", "dfine-x", "rfdetr-s", "rfdetr-m", "rfdetr-b"):
        for nms in (None, 0.4, 0.6) if model.startswith("yolo") else (0.4, 0.6):
            name = model if nms is None else f"{model}-nms{nms:.2f}"
            cameras = {}
            for scene, (frames, camera_names) in SUBSET.items():
                for camera in camera_names:
                    key = f"{scene}/{camera}"
                    (file,) = [
                        p
                        for cache in args.cache
                        for p in cache.glob(f"detections/*/{model}/{scene}/{scene}_{camera}.npy")
                    ]
                    results["detection_sha256"][f"{model}/{key}"] = sha256(file)
                    raw = np.load(file, allow_pickle=False)
                    raw = raw[(raw[:, 0] >= 1) & (raw[:, 0] <= frames)]
                    boxes = raw if nms is None else per_frame_nms(raw, nms)
                    gt = np.loadtxt(args.dataset / "validation" / key / "gt/gt.txt", delimiter=",", ndmin=2)[:, :6]
                    gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= frames)]
                    cameras[key] = audit(boxes, gt)
            results["models"][name] = dict(
                cameras=cameras,
                scenes={
                    scene: aggregate([row for key, row in cameras.items() if key.startswith(scene + "/")])
                    for scene in SUBSET
                },
            )
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            print(name, results["models"][name]["scenes"]["S05"], flush=True)


if __name__ == "__main__":
    main()
