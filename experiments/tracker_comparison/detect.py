"""Generate a YOLO26x detection cache for one CityFlowV2 camera (CUDA, Apple MPS or CPU).

Reproduces alt1_detect_cache.py from commit f38b08f1 (poc/sam-and-yolo-pipeline)
for the YOLO26x / Ultralytics backend only.

Identical settings to the source:
  - imgsz 640, conf >= 0.1, classes [2, 5, 7] (car/bus/truck)
  - output format: float32 (N, 7) = [frame(1-based), x, y, w, h, score, coco_cls]
  - output: <out-dir>/<SCEN>_<CAM>.npy plus <SCEN>_<CAM>.json run stats; default out-dir
    cache/dets/yolo26x/ (the Mac caches). Use a separate --out-dir for CUDA caches, e.g.
    cache/dets_cuda_fp32/yolo26x/. Existing caches are never overwritten without --overwrite.
  - every run uses float32 and batch size 1 (one frame per predict call) on any device; the stats
    JSON records the device and precision Ultralytics actually used, GPU, library versions, git
    commit and the SHA-256 of the weights
  - dataset root: $CITYFLOW_DATASET if set, else <repo>/dataset/AICity22_Track1_MTMC_Tracking

Differences from the original CUDA run (documented, not bugs):
  - Device: the Mac caches were made on MPS; original used CUDA
  - Precision: float32; original used half=True (FP16) on CUDA.
    MPS+float16 is supported by Ultralytics but causes accuracy degradation on
    some YOLOv8/YOLO26 layers; float32 is used here for reliability.
    Box coordinates and scores may differ from the CUDA FP16 run by < 0.001;
    no effect on tracker evaluation at the ms/frame scale.
  - Batch size: 1; original used 8. Memory constraint on 8 GB unified memory.
  - gpu_guard() / torch.cuda stats: omitted (CUDA-only utilities).
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("CITYFLOW_DATASET",
                      os.path.join(REPO_ROOT, "dataset", "AICity22_Track1_MTMC_Tracking"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "dets", "yolo26x")

SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation", "S06": "test"}
COCO = {"car": 2, "bus": 5, "truck": 7}

ap = argparse.ArgumentParser(
    description="Generate YOLO26x detection cache for one CityFlowV2 camera (CUDA, MPS or CPU).")
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--max-frames", type=int, default=300,
                help="Stop after this many frames (default 300 for smoke test; source uses 600 for S02)")
ap.add_argument("--imgsz", type=int, default=640, help="Inference image size (source default: 640)")
ap.add_argument("--conf", type=float, default=0.1, help="Minimum detection confidence (source default: 0.1)")
ap.add_argument("--weights", default="yolo26x.pt",
                help="Path to yolo26x.pt, or just 'yolo26x.pt' to auto-download")
ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                help="Inference device. auto = CUDA if available, else MPS, else CPU")
ap.add_argument("--out-dir", default=None,
                help="Cache directory (default: cache/dets/yolo26x, the Mac caches). Use a separate "
                     "directory for other devices, e.g. cache/dets_cuda_fp32/yolo26x")
ap.add_argument("--overwrite", action="store_true", help="Allow replacing an existing cache file")
ap.add_argument("--out-suffix", default="",
                help="Suffix appended to output filename before .npy, e.g. '_f600'. "
                     "Use when a cache for this camera already exists and must be preserved.")
args = ap.parse_args()

# ── device selection ─────────────────────────────────────────────────────────
if args.device == "auto":
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
else:
    device = args.device
if device == "cuda" and not torch.cuda.is_available():
    sys.exit(f"ERROR: --device cuda requested but torch {torch.__version__} sees no usable CUDA GPU")
if device == "mps" and not torch.backends.mps.is_available():
    sys.exit("ERROR: --device mps requested but MPS is not available")
if device == "cuda":
    # plain float32 (as on the Mac): no TF32 in matmuls/convolutions (TF32 exists only on Ampere and newer)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
OUT = os.path.abspath(args.out_dir) if args.out_dir else OUT
out_npy = os.path.join(OUT, f"{args.scen}_{args.cam}{args.out_suffix}.npy")
if os.path.exists(out_npy) and not args.overwrite:
    sys.exit(f"ERROR: {out_npy} exists; use another --out-dir or pass --overwrite")
print(f"Device: {device}  (output: {out_npy})")

# ── model ────────────────────────────────────────────────────────────────────
from ultralytics import YOLO

w = args.weights
if not os.path.isabs(w) and not os.path.exists(w):
    # check weights/ directory in repo (where the team stores them)
    candidate = os.path.join(REPO_ROOT, "experiments", "weights", w)
    if os.path.exists(candidate):
        w = candidate
        print(f"Weights: {w} (from experiments/weights/)")
    else:
        print(f"Weights: '{w}' not found locally; Ultralytics will auto-download to ~/.cache/")
weights_path = os.path.abspath(w) if os.path.exists(w) else w
model = YOLO(w)
ckpt = getattr(model, "ckpt_path", None)
if ckpt and os.path.exists(str(ckpt)):
    weights_path = os.path.abspath(ckpt)
weights_sha256 = hashlib.sha256(open(weights_path, "rb").read()).hexdigest() if os.path.exists(weights_path) else None
model.to(device)
print(f"Model loaded. device={device}, imgsz={args.imgsz}, conf={args.conf}")

classes = list(COCO.values())  # [2, 5, 7]

# ── video ────────────────────────────────────────────────────────────────────
video = os.path.join(DATA, SPLIT_OF[args.scen], args.scen, args.cam, "vdo.avi")
if not os.path.exists(video):
    sys.exit(f"ERROR: video not found: {video}")

cap = cv2.VideoCapture(video)
total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {video}")
print(f"  total frames in video: {total_video_frames}, fps: {cap.get(cv2.CAP_PROP_FPS)}")

# ── detection loop ───────────────────────────────────────────────────────────
os.makedirs(OUT, exist_ok=True)
rows = []
n = 0
t0 = time.perf_counter()

for f in range(1, args.max_frames + 1):
    ok, frame = cap.read()
    if not ok:
        print(f"  WARNING: video ended at frame {f - 1} (expected {args.max_frames})")
        break
    # predict on a single frame (batch size 1)
    results = model.predict(
        frame,
        imgsz=args.imgsz,
        conf=args.conf,
        classes=classes,
        # half/quantize not passed: defaults to float32 on MPS/CPU.
        # Original CUDA run used half=True (FP16); documented difference.
        device=device,
        verbose=False,
    )
    for r in results:
        b = r.boxes
        if len(b):
            xyxy = b.xyxy.cpu().numpy()           # (M, 4) x1 y1 x2 y2
            xywh = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]  # → x y w h
            s = b.conf.cpu().numpy()
            c = b.cls.cpu().numpy()
            for row in np.c_[np.full(len(s), f), xywh, s, c]:
                rows.append(row)
    n += 1
    if n % 50 == 0:
        elapsed = time.perf_counter() - t0
        print(f"  frame {f}/{args.max_frames}  ({elapsed:.1f}s, {n / elapsed:.1f} fps)", flush=True)

cap.release()
elapsed = time.perf_counter() - t0

# ── what Ultralytics actually ran ────────────────────────────────────────────
pred = model.predictor
actual_device = str(pred.device) if pred is not None else None
actual_fp16 = bool(getattr(pred.model, "fp16", False)) if pred is not None else None
if pred is not None:
    if torch.device(actual_device).type != device:
        sys.exit(f"ERROR: requested device {device} but Ultralytics ran on {actual_device}; cache not written")
    if actual_fp16:
        sys.exit("ERROR: Ultralytics ran in FP16; this script must run float32; cache not written")

# ── save cache ───────────────────────────────────────────────────────────────
arr = np.array(rows, dtype=np.float32).reshape(-1, 7) if rows else np.zeros((0, 7), dtype=np.float32)
np.save(out_npy, arr)

# validate cache
frame_ids = np.unique(arr[:, 0].astype(int)) if len(arr) else np.array([], int)
print(f"\nCache saved: {out_npy}")
print(f"  shape: {arr.shape}")
print(f"  frames with detections: {len(frame_ids)} / {n}")
print(f"  dets per frame (across all {n} frames): {len(arr) / max(n, 1):.2f}")
print(f"  score range: {arr[:, 5].min():.3f} – {arr[:, 5].max():.3f}" if len(arr) else "  (no detections)")
print(f"  frame range: {int(arr[:, 0].min())} – {int(arr[:, 0].max())}" if len(arr) else "")
print(f"  processed frames: 1–{n} (inclusive, {n} frames total)")
print(f"  elapsed: {elapsed:.1f}s  ({n / elapsed:.1f} fps)")

# ── stats JSON ───────────────────────────────────────────────────────────────
import ultralytics

from track import run_environment

gpu = None
if device == "cuda":
    import subprocess
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i",
                          str(torch.cuda.current_device())], capture_output=True, text=True)
    gpu = dict(name=torch.cuda.get_device_name(0),
               compute_capability=".".join(map(str, torch.cuda.get_device_capability(0))),
               arch_list=torch.cuda.get_arch_list(), torch_cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), driver=smi.stdout.strip() or None,
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
               cudnn_benchmark=torch.backends.cudnn.benchmark)
stats = {
    "scen": args.scen,
    "cam": args.cam,
    "max_frames_requested": args.max_frames,
    "frames_processed": n,
    "frame_interval": f"1–{n}",
    "dets_per_frame": float(len(arr) / max(n, 1)),
    "fps": float(n / elapsed),
    "elapsed_s": round(elapsed, 2),
    "device": device,
    "actual_device": actual_device,
    "precision": "float16" if actual_fp16 else "float32",
    "batch_size": 1,
    "gpu": gpu,
    "weights": {"path": weights_path, "sha256": weights_sha256},
    "video": video,
    "cache_file": out_npy,
    "imgsz": args.imgsz,
    "conf": args.conf,
    "classes": classes,
    "source_half": False,
    "differences_from_source": [
        f"device={device} (source: CUDA)",
        f"{'float16' if actual_fp16 else 'float32'} (source: half=True/FP16 on CUDA)",
        "batch_size=1 (source: 8)",
    ],
    "software": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "platform": platform.machine(),
    },
    "environment": run_environment(),
}
stats_path = os.path.splitext(out_npy)[0] + ".json"
with open(stats_path, "w") as f_:
    json.dump(stats, f_, indent=2)
print(f"Stats: {stats_path}")
