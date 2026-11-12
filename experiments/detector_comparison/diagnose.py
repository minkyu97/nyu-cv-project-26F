"""Compare same-frame detections and BoT-SORT assignments on CityFlow S02/c008."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np

from detect import video_frames, video_path
from evaluate import detection_recall, iou_matrix, masked_accumulator, per_frame_nms, suppress, track_detections
from reproduce import SUBSET, sha256

MODELS = ("yolo26x", "rtdetrv2-r50")
METRICS = ("idf1", "idtp", "idfp", "idfn", "num_misses", "num_switches", "num_false_positives")
MATCHES = ("MATCH", "SWITCH")
FOCUS_GT = 124


def inputs(dataset, cache, model, scene, camera):
    frames = SUBSET[scene][0]
    filename = f"stats_{model}_{scene}_{frames}.json"
    files = [p for p in (cache / "detections").glob(f"*/{model}/{scene}/{filename}")
             if json.loads(p.read_text()).get(camera, {}).get("frames") == frames]
    if len(files) != 1:
        raise ValueError(f"Expected one {model} cache for {scene}/{camera} ({frames} frames), found {len(files)}")
    boxes_path = files[0].parent / f"{scene}_{camera}.npy"
    gt_path = dataset / "validation" / scene / camera / "gt" / "gt.txt"
    gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)[:, :6]
    gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= frames)]
    if not len(gt):
        raise ValueError(f"No annotations for {scene}/{camera} in frames 1–{frames}")
    return np.load(boxes_path), gt, frames, sha256(boxes_path)


def summarize(raw, gt, tracks, boxes):
    accumulator = masked_accumulator(tracks, gt)
    events = accumulator.mot_events.reset_index()
    metrics = mm.metrics.create().compute(accumulator, metrics=list(METRICS)).iloc[0]
    report = {key: float(metrics[key]) if key == "idf1" else int(metrics[key]) for key in METRICS}
    # An unmatched prediction is a metric FP only if it survived the original GT-overlap mask.
    extras = events[events.Type == "FP"]
    nearest = {}
    for row in extras.itertuples():
        g = gt[gt[:, 0] == row.FrameId]
        box = tracks[(tracks[:, 0] == row.FrameId) & (tracks[:, 1] == row.HId), 2:6]
        nearest[row.FrameId, row.HId] = int(g[np.argmax(iou_matrix(g[:, 2:6], box)), 1])
    report["extra_tracks"] = []
    for tid, count in extras.HId.value_counts().items():
        frames = extras.loc[extras.HId == tid, "FrameId"].tolist()
        report["extra_tracks"].append(dict(track_id=int(tid), count=int(count),
                                           nearest_gt_counts=dict(Counter(nearest[f, tid] for f in frames)),
                                           frames=frames))
    linked = events[events.Type.isin(MATCHES)]
    focus = linked.loc[linked.OId == FOCUS_GT, "HId"].value_counts()
    report["focus_gt_track_counts"] = {int(tid): int(count) for tid, count in focus.items()}
    report["switches"] = []
    for _, history in linked.groupby("OId", sort=False):
        for previous, current in zip(history.itertuples(), history.iloc[1:].itertuples()):
            if current.Type == "SWITCH":
                report["switches"].append(dict(gt_id=int(current.OId), frame=int(current.FrameId),
                                               before=int(previous.HId), after=int(current.HId)))
    report["raw_recall_at_025"] = detection_recall(raw, gt)[0]
    report["post_nms_recall_at_025"] = detection_recall(boxes, gt)[0]
    return report, events


def compare_frame(frame, gid, gt, runs):
    gt_box = gt[(gt[:, 0] == frame) & (gt[:, 1] == gid), 2:6]
    if len(gt_box) != 1:
        raise ValueError(f"Expected one annotation for GT {gid} at frame {frame}")
    records = {}
    for model, (boxes, tracks, events) in runs.items():
        detections = boxes[boxes[:, 0] == frame]
        det_iou = iou_matrix(gt_box, detections[:, 1:5])[0]
        rows = tracks[tracks[:, 0] == frame]
        track_iou = iou_matrix(gt_box, rows[:, 2:6])[0]
        assigned = events[(events.FrameId == frame) & (events.OId == gid) & events.Type.isin(MATCHES)]
        kept = assigned.HId.tolist()
        extras = events.loc[(events.FrameId == frame) & (events.Type == "FP"), "HId"].tolist()
        records[model] = {
            "detections": [dict(box=row[1:5].tolist(), confidence=float(row[5]), gt_iou=float(iou))
                           for row, iou in zip(detections, det_iou) if iou >= 0.3],
            "tracks": [dict(track_id=int(row[1]), box=row[2:6].tolist(), confidence=float(row[6]),
                            gt_iou=float(iou), status="matched" if row[1] in kept else
                            "metric FP" if row[1] in extras else "other match")
                       for row, iou in zip(rows, track_iou) if iou >= 0.3],
        }
    return dict(frame=frame, gt_id=gid, gt_box=gt_box[0].tolist(), models=records)


def write_panels(path, video, examples):
    colors = {"ground truth": (245, 195, 20), "matched": (70, 225, 65),
              "metric FP": (65, 75, 245), "other match": (0, 210, 240)}
    panels = []
    lookup = {entry["frame"]: entry for entry in examples}
    for frame, image in video_frames(video, max(lookup)):
        if frame not in lookup:
            continue
        example = lookup[frame]
        x, y, w, h = map(int, example["gt_box"])
        h_img, w_img = image.shape[:2]
        x0, y0 = max(0, x - 48), max(0, y - 40)
        x1, y1 = min(w_img, x + w + 48), min(h_img, y + h + 40)
        row = []
        for model, records in example["models"].items():
            panel = image[y0:y1, x0:x1].copy()
            boxes = [(example["gt_box"], f'GT {example["gt_id"]}', "ground truth")]
            boxes.extend((r["box"], f'ID {r["track_id"]}', r["status"]) for r in records["tracks"])
            for box, label, status in boxes:
                bx, by, bw, bh = map(int, box)
                left, top = bx - x0, by - y0
                cv2.rectangle(panel, (left, top), (left + bw, top + bh), colors[status], 2)
                text_y = top + 14 if status == "metric FP" else top - 4
                cv2.putText(panel, label, (left, max(11, text_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[status], 1)
            panel = cv2.resize(panel, (450, 330), interpolation=cv2.INTER_CUBIC)
            panel = cv2.copyMakeBorder(panel, 32, 4, 4, 4, cv2.BORDER_CONSTANT, value=(23, 23, 23))
            cv2.putText(panel, f"Frame {frame}   {model}", (12, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
            row.append(panel)
        panels.append(np.hstack(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(panels) != len(examples) or not cv2.imwrite(str(path), np.vstack(panels)):
        raise ValueError(f"Could not render all requested frames to {path}")


def scene_inputs(dataset, cache, scene):
    return {cam: inputs(dataset, cache, MODELS[1], scene, cam) for cam in SUBSET[scene][1]}


def score_postprocess(data, nms_iou=0.4, soft_sigma=None, new_track_thresh=None):
    scores = {}
    for camera, (raw, gt, frames, _) in data.items():
        boxes = suppress(raw, nms_iou, soft_sigma)
        tracks = track_detections(boxes, frames, new_track_thresh=new_track_thresh)
        metrics = mm.metrics.create().compute(
            masked_accumulator(tracks, gt), metrics=["idf1", "num_false_positives", "num_misses"],
        ).iloc[0]
        scores[camera] = dict(idf1=float(metrics.idf1), recall=detection_recall(boxes, gt)[0],
                              metric_fp=int(metrics.num_false_positives), misses=int(metrics.num_misses))
    result = {key: float(np.mean([s[key] for s in scores.values()])) for key in ("idf1", "recall")}
    return dict(result, cameras=scores)


def sweep_nms(dataset, cache):
    def score(scene, thresholds):
        data = scene_inputs(dataset, cache, scene)
        return {threshold: score_postprocess(data, nms_iou=threshold) for threshold in thresholds}

    development = score("S02", (0.60, 0.55, 0.50, 0.45, 0.40, 0.30))
    selected = max(development, key=lambda threshold: development[threshold]["idf1"])
    return dict(selected_iou=selected, S02=development, S05=score("S05", dict.fromkeys((0.60, selected))))


def sweep_postprocess(dataset, cache):
    data = {scene: scene_inputs(dataset, cache, scene) for scene in SUBSET}
    candidates = {
        "hard-nms": [dict(nms_iou=0.4)],
        "gaussian-soft-nms": [dict(soft_sigma=sigma) for sigma in (0.15, 0.30, 0.50, 0.75)],
        "higher-birth-threshold": [dict(new_track_thresh=value) for value in (0.35, 0.45, 0.55)],
    }
    reports = {}
    for name, options in candidates.items():
        trials = [dict(params=params, **score_postprocess(data["S02"], **params)) for params in options]
        selected = max(trials, key=lambda trial: trial["idf1"])
        params = selected["params"]
        reports[name] = dict(S02=trials, selected=params, S05=score_postprocess(data["S05"], **params))
    return dict(detector=MODELS[1], baseline=dict(nms_iou=0.4, new_track_thresh=0.25),
                detection_sha256={scene: {cam: item[3] for cam, item in rows.items()} for scene, rows in data.items()},
                methods=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("../../dataset/AICity22_Track1_MTMC_Tracking"))
    parser.add_argument("--cache", type=Path, required=True, help="Cache from run.sh with both detectors")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="Optional contact sheet of three same-frame comparisons")
    parser.add_argument("--sweep-nms", action="store_true", help="Also test NMS thresholds using the full benchmark cache")
    parser.add_argument("--sweep-postprocess", action="store_true", help="Select Soft-NMS and tracker options on S02")
    args = parser.parse_args()

    if args.sweep_postprocess:
        if args.sweep_nms or args.image:
            parser.error("--sweep-postprocess writes a separate report")
        result = sweep_postprocess(args.dataset, args.cache)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return

    report, runs = {}, {}
    for model in MODELS:
        raw, gt, frames, checksum = inputs(args.dataset, args.cache, model, "S02", "c008")
        boxes = per_frame_nms(raw) if model == MODELS[1] else raw
        tracks = track_detections(boxes, frames)
        report[model], events = summarize(raw, gt, tracks, boxes)
        report[model]["detection_sha256"] = checksum
        runs[model] = (boxes, tracks, events)

    examples = [compare_frame(f, FOCUS_GT, gt, runs) for f in (301, 447, 587)]
    video = video_path(args.dataset, "S02", "c008")
    gt_path = video.parent / "gt" / "gt.txt"
    result = dict(scene="S02", camera="c008", frames=frames, gt_boxes=len(gt), focus_gt_id=FOCUS_GT,
                  video_sha256=sha256(video), gt_sha256=sha256(gt_path),
                  models=report, same_frame_examples=examples)
    if args.sweep_nms:
        result["nms_sweep"] = sweep_nms(args.dataset, args.cache)
    if args.image:
        write_panels(args.image, video, examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
