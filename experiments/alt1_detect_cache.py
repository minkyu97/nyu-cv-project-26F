"""Alt C1: run one detector over whole camera videos and cache its vehicle detections (for detector/tracker comparisons).

Output per camera: results/alt/dets/<det>/<scen>_<cam>.npy rows [frame, x, y, w, h, score, coco_cls] (score >= 0.1,
classes car/bus/truck), plus a JSON with throughput (decode + preprocess + model + postprocess) and peak VRAM.
Backends: Ultralytics (YOLO26, RT-DETR) and Hugging Face transformers (D-FINE, RF-DETR, OWLv2 text-prompted).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from common import OUT, ROOT, cams, gpu_guard, iter_frames, video_path

DETS = {  # name -> (backend, weights / repo)
    "yolo26x": ("ultra", "yolo26x.pt"),
    "yolo26m": ("ultra", "yolo26m.pt"),
    "rtdetr-x": ("ultra", "rtdetr-x.pt"),
    "dfine-x": ("hf", "ustc-community/dfine-xlarge-obj2coco"),
    "rfdetr-b": ("hf", "roboflow/rf-detr-base"),
    "owlv2-b": ("owl", "google/owlv2-base-patch16-ensemble"),
}
COCO = {"car": 2, "bus": 5, "truck": 7}

ap = argparse.ArgumentParser()
ap.add_argument("--det", required=True, choices=sorted(DETS))
ap.add_argument("--scen", default="S02")
ap.add_argument("--cams", nargs="*", default=None)
ap.add_argument("--max-frames", type=int, default=None)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--stats-tag", default="", help="suffix for the stats json (keeps benchmark-only runs separate)")
args = ap.parse_args()
gpu_guard(0.7)
backend, ref = DETS[args.det]

if backend == "ultra":
    from ultralytics import RTDETR, YOLO

    w = os.path.join(ROOT, "weights", ref)
    model = (RTDETR if ref.startswith("rtdetr") else YOLO)(w if os.path.exists(w) else ref)

    def detect(frames):
        out = []
        for r in model.predict(frames, imgsz=args.imgsz, conf=0.1, classes=list(COCO.values()), half=True, verbose=False):
            b = r.boxes
            xyxy, s, c = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
            out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], s, c])
        return out
else:
    from transformers import AutoModelForObjectDetection, AutoProcessor

    proc = AutoProcessor.from_pretrained(ref)
    if backend == "owl":
        from transformers import Owlv2ForObjectDetection

        model = Owlv2ForObjectDetection.from_pretrained(ref, dtype=torch.float16).cuda().eval()
        queries = ["a photo of a car", "a photo of a bus", "a photo of a truck"]
        qcls = [2, 5, 7]
    else:
        model = AutoModelForObjectDetection.from_pretrained(ref, dtype=torch.float16).cuda().eval()
        keep = {i: COCO[n] for i, n in model.config.id2label.items() if n in COCO}

    @torch.inference_mode()
    def detect(frames):
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        sizes = [f.shape[:2] for f in frames]
        if backend == "owl":
            inp = proc(text=[queries] * len(rgb), images=rgb, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            res = proc.post_process_grounded_object_detection(model(**inp), threshold=0.1, target_sizes=sizes)
        else:
            inp = proc(images=rgb, return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            res = proc.post_process_object_detection(model(**inp), threshold=0.1, target_sizes=sizes)
        out = []
        for r in res:
            lab = r["labels"].cpu().numpy()
            if backend == "owl":
                cls = np.array([qcls[i] for i in lab])
                m = np.ones(len(lab), bool)
            else:
                m = np.array([int(i) in keep for i in lab], bool)
                cls = np.array([keep.get(int(i), -1) for i in lab])
            xyxy = r["boxes"].float().cpu().numpy()[m]
            out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r["scores"].float().cpu().numpy()[m], cls[m]])
        return out

odir = os.path.join(OUT, "alt", "dets", args.det)
os.makedirs(odir, exist_ok=True)
stats = {}
torch.cuda.reset_peak_memory_stats()
for cam in args.cams or cams(args.scen):
    rows, n, t_warm = [], 0, None
    t0 = time.time()
    buf, idx = [], []
    for f, frame in iter_frames(video_path(args.scen, cam), 1, args.max_frames):
        buf.append(frame)
        idx.append(f)
        if len(buf) == args.bs:
            for fi, d in zip(idx, detect(buf)):
                rows += [[fi, *r] for r in d]
            n += len(buf)
            buf, idx = [], []
            if t_warm is None and n >= 4 * args.bs:
                t_warm, n_warm = time.time(), n
    if buf:
        for fi, d in zip(idx, detect(buf)):
            rows += [[fi, *r] for r in d]
        n += len(buf)
    dt = time.time() - t0
    np.save(os.path.join(odir, f"{args.scen}_{cam}.npy"), np.array(rows, np.float32).reshape(-1, 7))
    fps_warm = (n - n_warm) / (time.time() - t_warm) if t_warm and n > n_warm else None
    stats[cam] = dict(frames=n, fps=n / dt, fps_warm=fps_warm, dets_per_frame=len(rows) / max(n, 1))
    print(args.det, args.scen, cam, {k: round(v, 2) if isinstance(v, float) else v for k, v in stats[cam].items()}, flush=True)
stats["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 1024**3
tag = f"{args.det}_{args.scen}" + (f"_{args.max_frames}" if args.max_frames else "") + args.stats_tag
json.dump(stats, open(os.path.join(odir, f"stats_{tag}.json"), "w"), indent=1)
print("peak VRAM GiB", round(stats["peak_vram_gib"], 2))
