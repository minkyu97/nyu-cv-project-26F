"""Benchmark detector configurations using a fixed BoT-SORT evaluator.

Run new inference or replay checksum-verified detection boxes. Select external
NMS on S02 and report S05 without choosing settings from S05.
"""

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from analyze_errors import audit as identity_audit
from detect import video_path
from detector_models import NATIVE, SUPPORTED_MODELS, build_detector
from evaluate import per_frame_nms, track_detections
from localization_audit import aggregate
from localization_audit import audit as box_audit
from reproduce import SUBSET, sha256

# Fixed 100-frame screening windows.
SCREEN = {"S02": {"c008": (501, 600), "c009": (1, 100)}, "S05": {"c020": (801, 900), "c029": (601, 700)}}
FULL = {scene: {cam: (1, count) for cam in cams} for scene, (count, cams) in SUBSET.items()}


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize(device)


def cache_window(detect, args, scene, camera, start, end):
    cap = cv2.VideoCapture(str(video_path(args.dataset, scene, camera)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    rows = []
    durations = []
    count = 0
    try:
        for first in range(start, end + 1, args.batch):
            t = perf_counter()
            frames = []
            for index in range(first, min(first + args.batch, end + 1)):
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"Could not read {scene}/{camera} frame {index}")
                frames.append(im)
            decoded = perf_counter() - t
            t = perf_counter()
            values = detect(frames)
            synchronize(args.device)
            inference = perf_counter() - t
            if len(values) != len(frames):
                raise ValueError("Detector must return one box array per frame")
            for index, boxes in zip(range(first, first + len(frames)), values):
                if not np.isfinite(boxes).all():
                    raise ValueError(f"Non-finite boxes at {scene}/{camera} frame {index}")
                rows.extend([index - start + 1, *b] for b in boxes)
            count += len(frames)
            durations.append([len(frames), decoded, inference])
    finally:
        cap.release()
    if count != end - start + 1:
        raise ValueError(f"Incomplete clip {scene}/{camera}")
    return np.asarray(rows, np.float32).reshape(-1, 7), durations


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=["screen", "full", "smoke", "full-validation"], default="screen")
    p.add_argument("--device", default="cuda", help="cpu, mps, cuda, or cuda:<index>")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--batch", type=int, default=8)
    replay = p.add_mutually_exclusive_group()
    replay.add_argument("--reuse-archive", type=Path)
    replay.add_argument(
        "--reuse-cache", type=Path, help="Replay a completed model directory with result.json and .npy files"
    )
    replay.add_argument("--resume", action="store_true", help="Resume a partial full-validation inference run")
    args = p.parse_args()
    if not (args.reuse_cache or args.reuse_archive):
        if args.model in NATIVE and args.upstream is None:
            p.error("native models require --upstream")
        if args.model in ("yolo26x", "yolo26x-o2o", "rtdetrv4-m") and args.weights is None:
            p.error("this checkpoint requires --weights")
    if args.batch <= 0:
        p.error("--batch must be positive")
    if args.device == "cpu" and args.dtype == "float16" and not (args.reuse_cache or args.reuse_archive):
        p.error("CPU inference requires --dtype float32")
    if args.reuse_cache and args.reuse_cache.resolve() == args.out.resolve():
        p.error("replay requires a separate output directory")
    if args.resume and args.scope != "full-validation":
        p.error("--resume requires --scope full-validation")
    return args


NMS_SETTINGS = (None, 0.4, 0.6)
WARMUP_BATCHES = 4
SMOKE = {"S02": {"c009": (1, 16)}}
WINDOWS = {"screen": SCREEN, "full": FULL, "smoke": SMOKE}


def full_validation_windows(dataset):
    """Use complete S02/S05 clips from the official camera frame metadata."""
    windows = {}
    for scene, expected_cameras, expected_frames in (("S02", 4, 8109), ("S05", 19, 73845)):
        rows = (dataset / "cam_framenum" / f"{scene}.txt").read_text().splitlines()
        cameras = {camera: (1, int(count)) for camera, count in (row.split() for row in rows if row.strip())}
        if len(cameras) != expected_cameras or sum(end for _, end in cameras.values()) != expected_frames:
            raise ValueError(f"Unexpected full-validation metadata for {scene}")
        for camera in cameras:
            if (
                not video_path(dataset, scene, camera).is_file()
                or not (dataset / "validation" / scene / camera / "gt/gt.txt").is_file()
            ):
                raise FileNotFoundError(f"Missing full validation input: {scene}/{camera}")
        windows[scene] = dict(sorted(cameras.items()))
    return windows


def load_resume_report(out, fresh, windows):
    """Reuse only saved cameras with unchanged configuration and verified raw boxes."""
    report = json.loads((out / "result.json").read_text())
    for key in ("model", "scope", "device", "dtype", "batch", "torch", "gpu", "weights"):
        if report.get(key) != fresh.get(key):
            raise ValueError(f"Resume configuration changed: {key}")
    if report["windows"] != json.loads(json.dumps(windows)):
        raise ValueError("Resume validation windows changed")
    completed = set(report["camera_results"])
    expected = {f"{scene}/{camera}" for scene, cameras in windows.items() for camera in cameras}
    if completed != set(report["input_sha256"]) or not completed.issubset(expected):
        raise ValueError("Invalid saved camera set")
    for key, result in report["camera_results"].items():
        scene, camera = key.split("/")
        start, end = windows[scene][camera]
        raw = out / f"{scene}_{camera}.npy"
        if result["frames"] != end - start + 1 or sha256(raw) != report["input_sha256"][key]:
            raise ValueError(f"Invalid saved camera: {key}")
    if completed != expected:
        report.setdefault("resume_history", []).append(
            {
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "node": os.environ.get("SLURMD_NODENAME"),
                "completed_cameras": sorted(completed),
            }
        )
    print(f"Resume verified {len(completed)} completed cameras", flush=True)
    return report


def setup_run(args, windows):
    """Start a report and select inference or cached-box replay."""
    report = {
        "model": args.model,
        "scope": args.scope,
        "windows": windows,
        "device": args.device,
        "dtype": args.dtype,
        "batch": args.batch,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "camera_results": {},
        "input_sha256": {},
    }
    if args.device.startswith("cuda"):
        report["gpu"] = torch.cuda.get_device_name(args.device)
    source = None
    infer = None
    if args.reuse_cache:
        source = json.loads((args.reuse_cache / "result.json").read_text())
        if (
            source["model"] != args.model
            or source["scope"] != args.scope
            or source["windows"] != json.loads(json.dumps(windows))
            or "selected_nms" not in source
        ):
            raise ValueError("Cache model, scope, and windows must match a completed benchmark")
        report["archive"] = "completed-cache"
        report["weights"] = source.get("weights")
    elif args.reuse_archive:
        report["archive"] = "archived-detections"
    else:
        infer, report["weights"] = build_detector(args)
    return report, infer, source


def load_boxes(args, infer, source, scene, camera, start, end):
    """Return frame-relative boxes and measured decode/inference timings."""
    if args.reuse_cache:
        raw = args.reuse_cache / f"{scene}_{camera}.npy"
        if sha256(raw) != source["input_sha256"][f"{scene}/{camera}"]:
            raise ValueError(f"Cache checksum mismatch: {raw}")
        return np.load(raw, allow_pickle=False), []
    if args.reuse_archive:
        (raw,) = args.reuse_archive.glob(f"detections/*/{args.model}/{scene}/{scene}_{camera}.npy")
        boxes = np.load(raw, allow_pickle=False)
        boxes = boxes[(boxes[:, 0] >= start) & (boxes[:, 0] <= end)].copy()
        boxes[:, 0] -= start - 1
        return boxes, []
    return cache_window(infer, args, scene, camera, start, end)


def load_ground_truth(dataset, scene, camera, start, end):
    """Use the same clip and frame offsets for the tracker and the GT labels."""
    gt = np.loadtxt(dataset / "validation" / scene / camera / "gt/gt.txt", delimiter=",", ndmin=2)[:, :6]
    gt = gt[(gt[:, 0] >= start) & (gt[:, 0] <= end)].copy()
    gt[:, 0] -= start - 1
    if not len(gt):
        raise ValueError(f"No annotated vehicles in {scene}/{camera} frames {start}-{end}")
    return gt


def evaluate_camera(boxes, gt, frames, durations):
    """Replay identical detector boxes for each external NMS setting."""
    warm = np.asarray(durations[WARMUP_BATCHES:]) if len(durations) > WARMUP_BATCHES else None
    fps = float(warm[:, 0].sum() / warm[:, 1:].sum()) if warm is not None else None
    scores = {}
    for setting in NMS_SETTINGS:
        t = perf_counter()
        filtered = boxes if setting is None else per_frame_nms(boxes, setting)
        nms_time = perf_counter() - t
        t = perf_counter()
        tracks = track_detections(filtered, frames)
        track_time = perf_counter() - t
        diag = identity_audit(tracks, gt, filtered)
        scores[str(setting)] = {
            "idf1": diag["idf1"],
            "num_switches": diag["num_switches"],
            "num_misses": diag["num_misses"],
            "num_false_positives": diag["num_false_positives"],
            "box_audit": box_audit(filtered, gt),
            "nms_seconds": nms_time,
            "tracking_seconds": track_time,
        }
    return {"frames": frames, "detector_warm_fps": fps, "timings": durations, "settings": scores}


def aggregate_results(report, windows):
    """Camera-macro IDF1, GT-observation-weighted recall, and S02 NMS selection."""
    splits = {}
    for setting in map(str, NMS_SETTINGS):
        splits[setting] = {}
        for scene in windows:
            rows = [
                v["settings"][setting] for key, v in report["camera_results"].items() if key.startswith(scene + "/")
            ]
            splits[setting][scene] = dict(
                idf1=float(np.mean([r["idf1"] for r in rows])), **aggregate([r["box_audit"] for r in rows])
            )
    report["split_metrics"] = splits
    report["selected_nms"] = max(map(str, NMS_SETTINGS), key=lambda k: splits[k]["S02"]["idf1"])


def save_report(report, out):
    temp = out / "result.json.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(out / "result.json")


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    windows = full_validation_windows(args.dataset) if args.scope == "full-validation" else WINDOWS[args.scope]
    report, infer, source = setup_run(args, windows)
    if args.resume:
        report = load_resume_report(args.out, report, windows)
    # Save each completed camera immediately to retain evidence if a run fails.
    for scene, cameras in windows.items():
        for camera, (start, end) in cameras.items():
            key = f"{scene}/{camera}"
            if args.resume and key in report["camera_results"]:
                continue
            boxes, durations = load_boxes(args, infer, source, scene, camera, start, end)
            dest = args.out / f"{scene}_{camera}.npy"
            np.save(dest, boxes)
            report["input_sha256"][key] = sha256(dest)
            gt = load_ground_truth(args.dataset, scene, camera, start, end)
            if args.scope == "smoke" and not len(boxes):
                raise ValueError("No vehicle predictions on positive smoke clip")
            result = evaluate_camera(boxes, gt, end - start + 1, durations)
            report["camera_results"][key] = result
            if args.scope == "smoke" and result["settings"]["0.4"]["box_audit"]["counts"]["all/hits_0.30"] == 0:
                raise ValueError("No annotated vehicle matched in the smoke clip")
            save_report(report, args.out)
            print(
                args.model,
                key,
                "fps",
                result["detector_warm_fps"],
                "IDF1",
                {k: v["idf1"] for k, v in result["settings"].items()},
                flush=True,
            )
    aggregate_results(report, windows)
    save_report(report, args.out)


if __name__ == "__main__":
    main()
