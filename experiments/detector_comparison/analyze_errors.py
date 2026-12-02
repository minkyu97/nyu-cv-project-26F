"""Replay cached detections and separate tracking identity errors from missed boxes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import motmetrics as mm
import numpy as np

from evaluate import iou_matrix, masked_idf1, per_frame_nms, track_detections
from reproduce import SUBSET, sha256


def by_frame(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row[0])].append(row)
    return {frame: np.asarray(items) for frame, items in grouped.items()}


def audit(tracks, ground_truth, detections, match_iou=0.3):
    """Use the reference mask for scores and raw box overlaps for diagnostics."""
    actual = by_frame(ground_truth)
    predicted = by_frame(tracks)
    boxes = by_frame(detections[detections[:, 5] >= 0.25])
    acc = mm.MOTAccumulator(auto_id=False)
    duplicate_boxes, duplicate_tracks, hit_count = 0, 0, 0
    sizes = defaultdict(lambda: [0, 0])
    identities = defaultdict(Counter)
    evidence = []
    for frame in sorted(actual.keys() | predicted.keys()):
        gt = actual.get(frame, np.empty((0, 6)))
        pred = predicted.get(frame, np.empty((0, 8)))
        det = boxes.get(frame, np.empty((0, 7)))
        det_iou = iou_matrix(gt[:, 2:6], det[:, 1:5])
        ious = iou_matrix(gt[:, 2:6], pred[:, 2:6])
        keep = ious.max(axis=0) >= match_iou if len(gt) else np.zeros(len(pred), dtype=bool)
        distance = np.where(ious[:, keep] >= match_iou, 1 - ious[:, keep], np.nan)
        acc.update(gt[:, 1].astype(int).tolist(), pred[keep, 1].astype(int).tolist(),
                   distance, frameid=frame)
        if not len(gt):
            continue
        hits = (det_iou >= 0.3).any(axis=1)
        hit_count += int(hits.sum())
        # Extra overlapping candidates can be duplicates or distinct nearby cars.
        # Inspect the corresponding image before calling them duplicate objects.
        det_matches = (det_iou >= 0.3).sum(axis=1)
        track_matches = (ious >= 0.3).sum(axis=1)
        duplicate_boxes += int(np.maximum(det_matches - 1, 0).sum())
        duplicate_tracks += int(np.maximum(track_matches - 1, 0).sum())
        for row, hit, overlaps in zip(gt, hits, ious):
            area = row[4] * row[5]
            size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            sizes[size][0] += int(hit)
            sizes[size][1] += 1
            if len(overlaps) and overlaps.max() >= 0.3:
                # Best-overlap identity is a diagnostic, separate from MOT matching.
                identities[int(row[1])][int(pred[overlaps.argmax(), 1])] += 1
        evidence.append(dict(frame=frame, gt=len(gt), missed_boxes=int((~hits).sum()),
                             duplicate_boxes=int(np.maximum(det_matches - 1, 0).sum()),
                             duplicate_tracks=int(np.maximum(track_matches - 1, 0).sum())))
    metrics = ["idf1", "idp", "idr", "idtp", "idfp", "idfn", "num_switches",
               "num_false_positives", "num_misses", "num_fragmentations"]
    summary = mm.metrics.create().compute(acc, metrics=metrics, name="x").iloc[0]
    scores = {name: float(value) for name, value in summary.items()}
    if match_iou == 0.3:
        assert np.isclose(scores["idf1"], masked_idf1(tracks, ground_truth))
    scores.update(recall_at_025=hit_count / len(ground_truth),
                  annotated_boxes=len(ground_truth), duplicate_box_matches=duplicate_boxes,
                  duplicate_track_matches=duplicate_tracks,
                  size_recall={name: dict(hits=hits, total=total, recall=hits / total)
                               for name, (hits, total) in sizes.items()},
                  identities={str(gid): dict(counts) for gid, counts in identities.items()},
                  evidence=sorted(evidence, key=lambda r: (r["duplicate_tracks"], r["missed_boxes"]),
                                  reverse=True)[:5])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=["yolo26x", "rtdetrv2-r50"])
    parser.add_argument("--nms", type=float, nargs="+", default=[0.4, 0.6])
    parser.add_argument("--nms-yolo", action="store_true", help="Test external class-agnostic NMS on YOLO boxes")
    parser.add_argument("--camera", help="Optional SCENE/CAMERA for a focused audit")
    parser.add_argument("--match-iou", type=float, default=0.3)
    parser.add_argument("--track-buffer", type=int, help="Override BoT-SORT's lost-track buffer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1 or any(not 0 < threshold <= 1 for threshold in args.nms):
        parser.error("IoU thresholds must be in (0, 1]")
    if args.track_buffer is not None and args.track_buffer < 1:
        parser.error("--track-buffer must be positive")
    args.tracks.mkdir(parents=True, exist_ok=True)
    report = dict(protocol=f"GT-masked IoU {args.match_iou}, confidence 0.25, camera-macro IDF1",
                  methods={}, detection_sha256={})
    for model in args.models:
        settings = [None] if model.startswith("yolo") and not args.nms_yolo else args.nms
        for nms in settings:
            name = model if nms is None else f"{model}-nms{nms:.2f}"
            if args.track_buffer is not None:
                name += f"-buffer{args.track_buffer}"
            cameras = {}
            for scene, (frames, camera_names) in SUBSET.items():
                for camera in camera_names:
                    if args.camera and f"{scene}/{camera}" != args.camera:
                        continue
                    candidates = [file for cache in args.cache for file in
                                  cache.glob(f"detections/*/{model}/{scene}/{scene}_{camera}.npy")]
                    file, = candidates
                    raw = np.load(file, allow_pickle=False)
                    raw = raw[raw[:, 0] <= frames]
                    boxes = raw if nms is None else per_frame_nms(raw, nms)
                    gt = np.loadtxt(args.dataset / "validation" / scene / camera / "gt/gt.txt",
                                    delimiter=",", ndmin=2)[:, :6]
                    gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= frames)]
                    start = perf_counter()
                    tracked = track_detections(boxes, frames, track_buffer=args.track_buffer)
                    seconds = perf_counter() - start
                    cameras[f"{scene}/{camera}"] = dict(audit(tracked, gt, boxes, args.match_iou),
                                                       tracking_seconds=seconds)
                    report["detection_sha256"][f"{model}/{scene}/{camera}"] = sha256(file)
                    np.save(args.tracks / f"{name}_{scene}_{camera}.npy", tracked)
            macro = {scene: float(np.mean([value["idf1"] for key, value in cameras.items()
                                          if key.startswith(scene + "/")])) for scene in SUBSET
                     if any(key.startswith(scene + "/") for key in cameras)}
            report["methods"][name] = dict(nms_iou=nms, track_buffer=args.track_buffer,
                                          macro_idf1=macro, cameras=cameras)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(name, macro, flush=True)


if __name__ == "__main__":
    main()
