"""Cache vehicle boxes from CityFlow videos using the selected detector."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

VEHICLE_CLASSES = {"car": 2, "bus": 5, "truck": 7}


def video_path(dataset, scene, camera):
    return dataset / "validation" / scene / camera / "vdo.avi"


def video_frames(path, limit):
    capture = cv2.VideoCapture(str(path))
    try:
        for index in range(1, limit + 1):
            ok, frame = capture.read()
            if not ok:
                break
            yield index, frame
    finally:
        capture.release()


def load_detector(args, dtype):
    # Local checkpoints use Ultralytics. Pinned Hub revisions use Transformers.
    if args.revision is None:
        from ultralytics import RTDETR, YOLO

        model = (RTDETR if args.det == "rtdetr-x" else YOLO)(args.reference)

        def detect(frames):
            results = model.predict(frames, imgsz=640, conf=0.1, classes=list(VEHICLE_CLASSES.values()),
                                    device=args.device, quantize=16 if dtype == torch.float16 else 32,
                                    verbose=False)
            output = []
            for result in results:
                boxes = result.boxes
                xyxy, scores, classes = (v.float().cpu().numpy() for v in (boxes.xyxy, boxes.conf, boxes.cls))
                output.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], scores, classes])
            return output

        return detect

    from transformers import AutoModelForObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.reference, revision=args.revision)
    model = AutoModelForObjectDetection.from_pretrained(args.reference, dtype=dtype, revision=args.revision)
    model = model.to(args.device).eval()
    keep = {i: VEHICLE_CLASSES[name] for i, name in model.config.id2label.items() if name in VEHICLE_CLASSES}

    @torch.inference_mode()
    def detect(frames):
        rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
        sizes = [frame.shape[:2] for frame in frames]
        inputs = processor(images=rgb, return_tensors="pt").to(args.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        results = processor.post_process_object_detection(model(**inputs), threshold=0.1, target_sizes=sizes)
        output = []
        for result in results:
            labels = result["labels"].cpu().numpy()
            mask = np.array([int(label) in keep for label in labels], dtype=bool)
            classes = np.array([keep.get(int(label), -1) for label in labels])
            xyxy = result["boxes"].float().cpu().numpy()[mask]
            scores = result["scores"].float().cpu().numpy()[mask]
            output.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], scores, classes[mask]])
        return output

    return detect


def detect_camera(detect, path, frame_limit, batch_size, output):
    rows, count, warm_start = [], 0, None
    frames, indices = [], []
    start = time.time()
    for index, frame in video_frames(path, frame_limit):
        frames.append(frame)
        indices.append(index)
        if len(frames) == batch_size:
            # A detector output must exist for each input frame, even if it contains zero boxes.
            for frame_index, boxes in zip(indices, detect(frames), strict=True):
                rows.extend([frame_index, *box] for box in boxes)
            count += len(frames)
            frames, indices = [], []
            if warm_start is None and count >= 4 * batch_size:
                warm_start, warm_count = time.time(), count
    if frames:
        for frame_index, boxes in zip(indices, detect(frames), strict=True):
            rows.extend([frame_index, *box] for box in boxes)
        count += len(frames)

    elapsed = time.time() - start
    # Store one row per box as frame, x, y, width, height, confidence, and COCO class.
    np.save(output, np.array(rows, np.float32).reshape(-1, 7))
    fps_warm = (count - warm_count) / (time.time() - warm_start) if warm_start and count > warm_count else None
    return dict(frames=count, fps=count / elapsed, fps_warm=fps_warm, dets_per_frame=len(rows) / max(count, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--det", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--scen", required=True)
    parser.add_argument("--cams", nargs="+", required=True)
    parser.add_argument("--max-frames", type=int, required=True)
    parser.add_argument("--bs", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", choices=["float16", "float32"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cuda = args.device.startswith("cuda")
    if cuda:
        if args.device != "cuda":
            torch.cuda.set_device(args.device)
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.7)

    detect = load_detector(args, getattr(torch, args.dtype))
    args.out.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    stats = {}
    for camera in args.cams:
        output = args.out / f"{args.scen}_{camera}.npy"
        stats[camera] = detect_camera(detect, video_path(args.dataset, args.scen, camera),
                                      args.max_frames, args.bs, output)
        print(args.det, args.scen, camera, stats[camera], flush=True)
    stats["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 1024**3 if cuda else None
    (args.out / f"stats_{args.det}_{args.scen}_{args.max_frames}.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
