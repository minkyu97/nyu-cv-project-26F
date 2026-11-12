"""Run and compare the detectors from §9.3.1 with BoT-SORT fixed."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

HERE = Path(__file__).resolve().parent
# The local detector and evaluator are adapted from this baseline commit.
SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# Pin Ultralytics weights by file checksum and Hugging Face models by revision.
ULTRA = {
    "yolo26x": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
    "yolo26m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "rtdetr-x": "81071ffee0986edff2dd2d790da364843b66717cdc61d9491edb50790fd3345b",
}
HF = {
    "dfine-x": ("ustc-community/dfine-xlarge-obj2coco", "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"),
    "rfdetr-b": ("Roboflow/rf-detr-base", "7b95b089788e6c7db56d5ea9b0a07ca08ea6ac0a"),
}
EXTRA_HF = {
    "rtdetrv2-r50": ("PekingU/rtdetr_v2_r50vd", "282494075698cab9faa1096ae26856890030c817"),
}
HUB_MODELS = HF | EXTRA_HF
# Match the camera and frame ranges used for the reference results.
SUBSET = {
    "S02": (600, ("c006", "c007", "c008", "c009")),
    "S05": (1000, ("c010", "c016", "c020", "c025", "c029", "c033")),
}
METRICS = ("det_recall@0.25", "dets_per_frame@0.25", "botsort/idf1")
VIDEO_RATE = "dets_per_video_frame@0.25"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weight_file(cache, name):
    path = cache / f"{name}.pt"

    def verify(file):
        if sha256(file) != ULTRA[name]:
            raise ValueError(f"Weight checksum mismatch: {file}")

    if path.exists():
        verify(path)
    else:
        # Verify the download before making it available to other runs.
        with TemporaryDirectory(dir=cache) as folder:
            download = Path(folder) / path.name
            urlretrieve(f"{ASSETS}/{path.name}", download)
            verify(download)
            download.replace(path)


def detections(target, weights, model, scene, frames, cameras, args):
    filename = f"stats_{model}_{scene}_{frames}.json"

    def read_stats(directory):
        stats = json.loads((directory / filename).read_text())
        for cam in cameras:
            if stats[cam]["frames"] != frames or not (directory / f"{scene}_{cam}.npy").is_file():
                raise ValueError(f"Incomplete detections for {model} {scene} {cam}")
        return stats

    # Reuse existing detections or publish a new cache after all cameras pass validation.
    if not target.exists():
        reference = HUB_MODELS[model][0] if model in HUB_MODELS else weights / f"{model}.pt"
        revision = ["--revision", HUB_MODELS[model][1]] if model in HUB_MODELS else []
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as folder:
            pending = Path(folder)
            # Use the same uv environment in a separate process so each detector releases GPU memory.
            subprocess.run([
                sys.executable, HERE / "detect.py", "--dataset", args.dataset, "--det", model,
                "--reference", str(reference), "--scen", scene, "--cams", *cameras,
                "--max-frames", str(frames), "--bs", str(args.batch_size),
                "--device", args.device, "--dtype", args.dtype, "--out", pending, *revision,
            ], check=True)
            read_stats(pending)
            try:
                pending.rename(target)
            except OSError:
                # Another run may have published the same cache first.
                if not target.is_dir():
                    raise
    return read_stats(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=8)
    suppression = parser.add_mutually_exclusive_group()
    suppression.add_argument("--nms-iou", type=float, default=0.6, help="external NMS cutoff for DETR models")
    suppression.add_argument("--soft-nms-sigma", type=float, help="Gaussian Soft-NMS sigma for DETR models")
    parser.add_argument("--new-track-thresh", type=float, help="override the BoT-SORT new-track score threshold")
    parser.add_argument("--models", nargs="+", choices=[*ULTRA, *HUB_MODELS], default=[*ULTRA, *HF])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true", help="100 frames of S02 c009 only")
    scope.add_argument("--camera", help="run one benchmark camera, for example S02/c008")
    parser.add_argument("--frame-limit", type=int, help="cap the frame count per camera for a shorter comparison")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 < args.nms_iou <= 1:
        parser.error("--nms-iou must be in (0, 1]")
    if args.soft_nms_sigma is not None and (not math.isfinite(args.soft_nms_sigma) or args.soft_nms_sigma <= 0):
        parser.error("--soft-nms-sigma must be finite and positive")
    if args.new_track_thresh is not None and not 0 < args.new_track_thresh <= 1:
        parser.error("--new-track-thresh must be in (0, 1]")
    if args.device == "cpu" and args.dtype != "float32":
        parser.error("--device cpu requires --dtype float32")
    if args.frame_limit is not None and args.frame_limit < 1:
        parser.error("--frame-limit must be positive")
    args.models = list(dict.fromkeys(args.models))
    args.dataset, args.cache = (path.resolve() for path in (args.dataset, args.cache))

    import cv2
    import numpy as np
    import torch

    from detect import video_path
    from evaluate import evaluate_camera

    subsets = {"S02": (100, ("c009",))} if args.smoke else SUBSET
    if args.camera:
        scene, _, camera = args.camera.partition("/")
        if scene not in SUBSET or camera not in SUBSET[scene][1]:
            parser.error("--camera must be a benchmark SCENE/CAMERA pair")
        subsets = {scene: (SUBSET[scene][0], (camera,))}
    if args.frame_limit is not None:
        subsets = {scene: (min(frames, args.frame_limit), cameras) for scene, (frames, cameras) in subsets.items()}
    # Include video contents and inference settings in the cache key.
    # Replacing a video at the same path must trigger fresh detections.
    provenance = dict(device=args.device, dtype=args.dtype, batch_size=args.batch_size, platform=platform.platform(),
                      torch=torch.__version__, opencv=cv2.__version__, reference_commit=SOURCE_COMMIT,
                      mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                      detector_sha256=sha256(HERE / "detect.py"),
                      lock_sha256=sha256(HERE / "uv.lock"), video_sha256={
                          f"{scene}/{cam}": sha256(video_path(args.dataset, scene, cam))
                          for scene, (_, cameras) in subsets.items() for cam in cameras
                      })
    if args.device.startswith("cuda"):
        provenance["gpu"] = torch.cuda.get_device_name(torch.device(args.device).index)
    profile = hashlib.sha256(json.dumps([provenance, subsets, ULTRA, HF], sort_keys=True).encode()).hexdigest()[:16]
    provenance["evaluator_sha256"] = sha256(HERE / "evaluate.py")
    weights = args.cache / "weights"
    weights.mkdir(parents=True, exist_ok=True)

    # Finish all detector runs before scoring their cached boxes.
    caches, stats = {}, {}
    for model in args.models:
        if model in ULTRA:
            weight_file(weights, model)
        # Additional checkpoints get their own cache keys without invalidating the original five.
        model_profile = profile
        if model in EXTRA_HF:
            model_profile = hashlib.sha256(json.dumps([profile, EXTRA_HF[model]]).encode()).hexdigest()[:16]
        for scene, (frames, cameras) in subsets.items():
            target = args.cache / "detections" / model_profile / model / scene
            caches[model, scene] = target
            stats[model, scene] = detections(target, weights, model, scene, frames, cameras, args)

    reference = {}
    # Only a full run covers the same cameras and frames as the baseline.
    if subsets == SUBSET:
        reference = json.loads((HERE / "results/reference-metrics.json").read_text())["models"]
    result = dict(provenance=provenance, smoke=args.smoke, models={})
    if args.frame_limit is not None:
        result["frame_limit"] = args.frame_limit
    for model in args.models:
        # Use the reference NMS settings and hold BoT-SORT fixed for all detectors.
        use_nms = not model.startswith("yolo")
        runs = {}
        for scene, (frames, camera_names) in subsets.items():
            cameras = {
                cam: dict(frames=frames, fps_warm=stats[model, scene][cam]["fps_warm"],
                          **evaluate_camera(args.dataset, scene, cam, caches[model, scene], frames, use_nms,
                                            nms_iou=args.nms_iou, soft_sigma=args.soft_nms_sigma,
                                            new_track_thresh=args.new_track_thresh))
                for cam in camera_names
            }
            observed = {key: float(np.mean([camera[key] for camera in cameras.values()]))
                        for key in (*METRICS, VIDEO_RATE)}
            runs[scene] = dict(observed=observed, cameras=cameras)
            reference_nms = not use_nms or (args.nms_iou == 0.6 and args.soft_nms_sigma is None)
            if model in reference and reference_nms and args.new_track_thresh is None:
                # Compare the legacy annotated-frame rate using the same denominator.
                original = reference[model][scene]
                runs[scene].update(original=original, delta={key: observed[key] - original[key] for key in METRICS})
        hard_nms = use_nms and args.soft_nms_sigma is None
        result["models"][model] = dict(class_agnostic_nms_iou=args.nms_iou if hard_nms else None,
                                       weights=ULTRA.get(model) or HUB_MODELS[model], scenarios=runs)
        if use_nms and args.soft_nms_sigma is not None:
            result["models"][model]["soft_nms_sigma"] = args.soft_nms_sigma
        if args.new_track_thresh is not None:
            result["models"][model]["new_track_thresh"] = args.new_track_thresh
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Replace the result only after writing the complete JSON file.
    with TemporaryDirectory(dir=args.out.parent) as folder:
        output = Path(folder) / args.out.name
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        output.replace(args.out)


if __name__ == "__main__":
    main()
