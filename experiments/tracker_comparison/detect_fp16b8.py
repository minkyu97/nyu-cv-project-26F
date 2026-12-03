"""YOLO26x detection caches under main's detection settings (fp16, batch 8), for every camera of the given scenes.

Reproduces vehicle_search/vehicle_search/detect.py::_yolo and ::detect_camera at commit fd36099 (main, merge of #11):
  - frames decoded sequentially with OpenCV to the end of the video, passed to model.predict in batches of 8 consecutive
    frames (the last batch may be shorter)
  - predict(frames, imgsz=640, conf=0.1, classes=[2, 5, 7], quantize=16, device="cuda", verbose=False)
  - the decode must reach min(header frame count, cam_framenum/<scene>.txt), else the camera fails and no cache is written
Differences from #11 that remain: torch 2.15.0+cu132 / numpy 1.26.4 here vs torch 2.10.0+cu128 / numpy 2.5.4 on main.

Output per camera: <out-dir>/<SCENE>_<cam>.npy (float32 rows [frame, x, y, w, h, score, cls], 1-based frames) and
<SCENE>_<cam>.json (written last; same keys as detect.py's stats plus `reference`). A camera whose JSON exists is
skipped; nothing is ever overwritten.

Usage:
  CUDA_VISIBLE_DEVICES=1 uv run --locked python detect_fp16b8.py --out-dir cache/full/dets_fp16b8/yolo26x
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from track import run_environment

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CITYFLOW_DATASET", os.path.join(HERE, "..", "..", "dataset", "AICity22_Track1_MTMC_Tracking"))
SPLIT = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation"}
SETTINGS = dict(imgsz=640, conf=0.1, classes=[2, 5, 7], quantize=16, batch=8)
REFERENCE = "vehicle_search/vehicle_search/detect.py::_yolo, ::detect_camera at fd36099 (main, #11)"


def expected_frames(scene, cam, header):
    """min(header frame count, cam_framenum listing), as vehicle_search dataset.expected_frames."""
    path = os.path.join(DATA, "cam_framenum", f"{scene}.txt")
    listed = {}
    if os.path.exists(path):
        listed = {c: int(n) for c, n in (line.split() for line in open(path) if line.strip())}
    return min(header, listed.get(cam, header))


def detect_camera(model, video, expected):
    rows, buf, last = [], [], 0

    def flush():
        for (f, _), r in zip(buf, model.predict([b[1] for b in buf], imgsz=SETTINGS["imgsz"], conf=SETTINGS["conf"],
                                                classes=SETTINGS["classes"], quantize=SETTINGS["quantize"],
                                                device="cuda", verbose=False)):
            xyxy = r.boxes.xyxy.cpu().numpy()
            d = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r.boxes.conf.cpu().numpy(),
                      r.boxes.cls.cpu().numpy()].astype(np.float32)
            rows.append(np.c_[np.full(len(d), f, np.float32), d])
        buf.clear()

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    idx = 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf.append((idx, frame))
        last = idx
        idx += 1
        if len(buf) == SETTINGS["batch"]:
            flush()
    if buf:
        flush()
    cap.release()
    if last < expected:
        raise RuntimeError(f"decoding of {video} stopped at frame {last}, expected frames 1-{expected}")
    return (np.concatenate(rows) if rows else np.zeros((0, 7), np.float32)), last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scenes", nargs="+", default=list(SPLIT))
    ap.add_argument("--weights", default=os.path.join(HERE, "yolo26x.pt"))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA is required (fp16 applies on CUDA only)")
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)

    import ultralytics
    from ultralytics import YOLO

    weights_sha = hashlib.sha256(open(args.weights, "rb").read()).hexdigest()
    model = YOLO(args.weights)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i",
                          os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], capture_output=True, text=True)
    gpu = dict(name=torch.cuda.get_device_name(0),
               compute_capability=".".join(map(str, torch.cuda.get_device_capability(0))),
               arch_list=torch.cuda.get_arch_list(), torch_cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), driver=smi.stdout.strip() or None,
               tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
               cudnn_benchmark=torch.backends.cudnn.benchmark)
    env = run_environment()

    for scene in args.scenes:
        root = os.path.join(DATA, SPLIT[scene], scene)
        for cam in sorted(c for c in os.listdir(root) if c.startswith("c")):
            npy = os.path.join(out, f"{scene}_{cam}.npy")
            js = os.path.splitext(npy)[0] + ".json"
            if os.path.exists(js):
                print(f"{scene}/{cam}: skip (exists)", flush=True)
                continue
            if os.path.exists(npy):
                os.remove(npy)  # left by an interrupted run of this script, in out-dir only
            video = os.path.join(root, cam, "vdo.avi")
            cap = cv2.VideoCapture(video)
            header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            expected = expected_frames(scene, cam, header)
            t0 = time.perf_counter()
            arr, n = detect_camera(model, video, expected)
            elapsed = time.perf_counter() - t0
            pred = model.predictor
            actual_device, actual_fp16 = str(pred.device), bool(getattr(pred.model, "fp16", False))
            if torch.device(actual_device).type != "cuda" or not actual_fp16:
                sys.exit(f"ERROR: {scene}/{cam} ran on {actual_device} fp16={actual_fp16}; expected cuda fp16; "
                         "cache not written")
            np.save(npy, arr)
            stats = {
                "scen": scene, "cam": cam, "max_frames_requested": None, "frames_processed": n,
                "frames_expected": expected, "header_frame_count": header, "frame_interval": f"1–{n}",
                "dets_per_frame": float(len(arr) / max(n, 1)), "fps": float(n / elapsed), "elapsed_s": round(elapsed, 2),
                "device": "cuda", "actual_device": actual_device, "precision": "float16",
                "batch_size": SETTINGS["batch"], "gpu": gpu, "weights": {"path": os.path.abspath(args.weights),
                                                                          "sha256": weights_sha},
                "video": video, "cache_file": npy, "imgsz": SETTINGS["imgsz"], "conf": SETTINGS["conf"],
                "classes": SETTINGS["classes"], "quantize": SETTINGS["quantize"], "reference": REFERENCE,
                "software": {"python": sys.version.split()[0], "torch": torch.__version__,
                             "ultralytics": ultralytics.__version__, "platform": platform.machine()},
                "environment": env,
            }
            tmp = js + ".tmp"
            with open(tmp, "w") as f:
                json.dump(stats, f, indent=2)
            os.replace(tmp, js)
            print(f"{scene}/{cam}: {n} frames, {len(arr)} dets ({len(arr) / n:.2f}/frame), {n / elapsed:.1f} fps",
                  flush=True)


if __name__ == "__main__":
    main()
