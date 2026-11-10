"""Reproduce the detector comparison with fixed offline BoT-SORT (report §9.3.1)."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch
from torchvision.ops import nms

SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
ULTRA = {
    "yolo26x": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
    "yolo26m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "rtdetr-x": "81071ffee0986edff2dd2d790da364843b66717cdc61d9491edb50790fd3345b",
}
HF = {
    "dfine-x": ("ustc-community/dfine-xlarge-obj2coco", "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"),
    "rfdetr-b": ("Roboflow/rf-detr-base", "7b95b089788e6c7db56d5ea9b0a07ca08ea6ac0a"),
}
VEHICLES = {"car": 2, "bus": 5, "truck": 7}
SUBSET = {
    "S02": (600, ("c006", "c007", "c008", "c009")),
    "S05": (1000, ("c010", "c016", "c020", "c025", "c029", "c033")),
}
METRICS = ("det_recall@0.25", "dets_per_frame@0.25", "botsort/idf1")


def weight_file(cache, name):
    path = cache / f"{name}.pt"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            temporary = Path(temp) / path.name
            urlretrieve(f"{ASSETS}/{path.name}", temporary)
            with temporary.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != ULTRA[name]:
                    raise ValueError(f"Downloaded weight checksum mismatch: {name}")
            temporary.replace(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ULTRA[name]:
            raise ValueError(f"Weight checksum mismatch: {path}")
    return path


def detector(name, device, dtype, cache):
    # Keep alt1's preprocessing and class mapping. Device and weights are explicit.
    if name in ULTRA:
        from ultralytics import RTDETR, YOLO

        model_type = RTDETR if name == "rtdetr-x" else YOLO
        model = model_type(str(weight_file(cache, name)))

        def predict(frames):
            outputs = model.predict(
                frames, imgsz=640, conf=0.1, classes=list(VEHICLES.values()),
                device=device, quantize=16 if dtype == torch.float16 else 32, verbose=False,
            )
            return [np.c_[r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy(),
                          r.boxes.cls.float().cpu().numpy()] for r in outputs]

        return predict

    from transformers import AutoModelForObjectDetection, AutoProcessor

    repo, revision = HF[name]
    processor = AutoProcessor.from_pretrained(repo, revision=revision)
    model = AutoModelForObjectDetection.from_pretrained(repo, revision=revision, dtype=dtype).to(device).eval()
    labels = {i: VEHICLES[label] for i, label in model.config.id2label.items() if label in VEHICLES}

    @torch.inference_mode()
    def predict(frames):
        sizes = [f.shape[:2] for f in frames]
        rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        outputs = processor.post_process_object_detection(model(**inputs), threshold=0.1, target_sizes=sizes)
        detections = []
        for output in outputs:
            classes = np.array([labels.get(int(label), -1) for label in output["labels"].cpu()])
            keep = classes >= 0
            detections.append(np.c_[output["boxes"].float().cpu().numpy()[keep],
                                    output["scores"].float().cpu().numpy()[keep], classes[keep]])
        return detections

    return predict


def detect_camera(predict, path, frames, batch_size, cache):
    from common import iter_frames

    if cache.is_file():
        with np.load(cache) as saved:
            return saved["detections"], float(saved["fps"])
    rows, batch, indices = [], [], []
    warm_start = time.monotonic()
    start_frame = 0
    count = 0
    for frame, image in iter_frames(str(path), 1, frames):
        count = frame
        batch.append(image)
        indices.append(frame)
        if len(batch) == batch_size or frame == frames:
            for index, boxes in zip(indices, predict(batch), strict=True):
                boxes[:, 2:4] -= boxes[:, :2]
                rows.append(np.c_[np.full(len(boxes), index), boxes])
            batch, indices = [], []
            if frame == 4 * batch_size and frame < frames:
                start_frame, warm_start = frame, time.monotonic()
    if count != frames:
        raise ValueError(f"{path}: decoded {count}/{frames} frames")
    fps = (count - start_frame) / (time.monotonic() - warm_start)
    detections = np.concatenate(rows).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
        temporary = Path(temp) / cache.name
        np.savez_compressed(temporary, detections=detections, fps=fps)
        temporary.replace(cache)
    return detections, fps


def evaluate(detections, gt, frames, use_nms):
    from arch_lib import make_tracker, track_step
    from common import eval_tracks_vs_gt, iou_matrix

    tracker = make_tracker("botsort")
    boxes_by_frame, gt_by_frame = defaultdict(list), defaultdict(list)
    for row in detections:
        boxes_by_frame[int(row[0])].append(row[1:])
    for row in gt:
        gt_by_frame[int(row[0])].append(row[2:6])
    tracked, hit_count, det_count = [], 0, 0
    for frame in range(1, frames + 1):
        boxes = np.asarray(boxes_by_frame[frame], dtype=np.float32).reshape(-1, 6)
        if use_nms and len(boxes):
            xyxy = np.c_[boxes[:, :2], boxes[:, :2] + boxes[:, 2:4]]
            keep = nms(torch.from_numpy(xyxy), torch.from_numpy(boxes[:, 4]), 0.6).numpy()
            boxes = boxes[np.sort(keep)]
        tracked.extend(track_step(tracker, frame, boxes))
        confident = boxes[boxes[:, 4] >= 0.25]
        det_count += len(confident)
        if frame in gt_by_frame and len(confident):
            hit_count += int((iou_matrix(np.asarray(gt_by_frame[frame]), confident[:, :4]).max(1) >= 0.3).sum())
    tracks = np.asarray(tracked).reshape(-1, 8)
    results = eval_tracks_vs_gt(tracks[:, :6], gt, frames=(1, frames))
    return dict(zip(METRICS, (hit_count / len(gt), det_count / len(gt_by_frame), results["idf1"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned reference worktree")
    parser.add_argument("--dataset", type=Path, required=True, help="Extracted CityFlowV2 Track 1 root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--models", nargs="+", choices=[*ULTRA, *HF], default=[*ULTRA, *HF])
    parser.add_argument("--smoke", action="store_true", help="100 frames of S02 c009 only")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("--device cpu requires --dtype float32")
    head = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if head != SOURCE_COMMIT:
        parser.error(f"--source must be checked out at {SOURCE_COMMIT}")
    source = args.source.resolve() / "experiments"
    sys.path.insert(0, str(source))
    from common import load_gt
    import common

    common.DATA = str(args.dataset.resolve())
    dtype = getattr(torch, args.dtype)
    weight_cache = args.cache / "weights"
    weight_cache.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda"):
        cuda_index = torch.device(args.device).index
        torch.cuda.set_per_process_memory_fraction(0.7, device=cuda_index)
    provenance = dict(device=args.device, dtype=args.dtype, batch_size=args.batch_size, platform=platform.platform(),
                      torch=torch.__version__, opencv=cv2.__version__, reference_commit=head)
    if args.device.startswith("cuda"):
        provenance["gpu"] = torch.cuda.get_device_name(cuda_index)
    reference = {key: json.loads((source / "results" / f"alt2_det_tracker_grid{suffix}.json").read_text())
                 for key, suffix in ((False, ""), (True, "_nms"))}
    result = dict(provenance=provenance, smoke=args.smoke, models={})
    subsets = {"S02": (100, ("c009",))} if args.smoke else SUBSET
    for name in args.models:
        print(f"Loading {name}", flush=True)
        use_nms = name not in ("yolo26x", "yolo26m")
        path_key = f"{name}/{args.device.replace(':', '-')}-{args.dtype}-bs{args.batch_size}"
        model_cache = args.cache / path_key
        model_cache.mkdir(parents=True, exist_ok=True)
        predict = detector(name, args.device, dtype, weight_cache)
        runs = {}
        for scenario, (frames, cameras) in subsets.items():
            per_camera = {}
            for cam in cameras:
                video = common.video_path(scenario, cam)
                cache = model_cache / f"{scenario}_{cam}_{frames}.npz"
                detections, fps = detect_camera(predict, video, frames, args.batch_size, cache)
                gt = load_gt(scenario, cam)
                metrics = evaluate(detections, gt[gt[:, 0] <= frames], frames, use_nms)
                per_camera[cam] = dict(frames=frames, fps_warm=fps, **metrics)
                print(f"{name} {scenario} {cam}: {fps:.1f} fps {metrics}", flush=True)
            averages = {key: float(np.mean([v[key] for v in per_camera.values()])) for key in METRICS}
            runs[scenario] = dict(observed=averages, cameras=per_camera)
            if not args.smoke:
                original = reference[use_nms][scenario][name + ("+nms" if use_nms else "")]
                runs[scenario]["original"] = {key: original[key] for key in METRICS}
                runs[scenario]["delta"] = {key: averages[key] - original[key] for key in METRICS}
        result["models"][name] = dict(class_agnostic_nms_iou=0.6 if use_nms else None,
                                      weights=ULTRA.get(name) or HF[name], scenarios=runs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.out)
        del predict


if __name__ == "__main__":
    main()
