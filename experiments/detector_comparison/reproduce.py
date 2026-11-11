"""Run the reference detector comparison with BoT-SORT fixed (§9.3.1)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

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
        with TemporaryDirectory(dir=cache) as folder:
            download = Path(folder) / path.name
            urlretrieve(f"{ASSETS}/{path.name}", download)
            verify(download)
            download.replace(path)


def run(experiments, script, *args):
    subprocess.run([sys.executable, experiments / script, *map(str, args)], cwd=experiments, check=True)


def detections(experiments, target, model, scene, frames, cameras, args):
    filename = f"stats_{model}_{scene}_{frames}.json"

    def read_stats(directory):
        stats = json.loads((directory / filename).read_text())
        for cam in cameras:
            if stats[cam]["frames"] != frames or not (directory / f"{scene}_{cam}.npy").is_file():
                raise ValueError(f"Incomplete detections for {model} {scene} {cam}")
        return stats

    if not target.exists():
        pending = experiments / "pending" / model / scene
        revision = ["--revision", HF[model][1]] if model in HF else []
        run(experiments, "alt1_detect_cache.py", "--det", model, "--scen", scene,
            "--cams", *cameras, "--max-frames", frames, "--bs", args.batch_size,
            "--device", args.device, "--dtype", args.dtype, "--out", pending, *revision)
        read_stats(pending)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            pending.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    stats = read_stats(target)
    gallery = experiments / "results/alt/dets" / model
    gallery.mkdir(parents=True, exist_ok=True)
    for name in (filename, *(f"{scene}_{cam}.npy" for cam in cameras)):
        (gallery / name).symlink_to(target / name)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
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
    args.models = list(dict.fromkeys(args.models))
    args.source, args.dataset, args.cache = (path.resolve() for path in (args.source, args.dataset, args.cache))
    git = ["git", "-C", str(args.source)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != SOURCE_COMMIT:
        parser.error(f"--source must be checked out at {SOURCE_COMMIT}")

    import cv2
    import torch

    subsets = {"S02": (100, ("c009",))} if args.smoke else SUBSET
    patch = Path(__file__).with_name("compat.patch").resolve()
    provenance = dict(device=args.device, dtype=args.dtype, batch_size=args.batch_size, platform=platform.platform(),
                      torch=torch.__version__, opencv=cv2.__version__, reference_commit=SOURCE_COMMIT,
                      mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), patch_sha256=sha256(patch),
                      lock_sha256=sha256(patch.with_name("uv.lock")), video_sha256={
                          f"{scene}/{cam}": sha256(args.dataset / "validation" / scene / cam / "vdo.avi")
                          for scene, (_, cameras) in subsets.items() for cam in cameras
                      })
    if args.device.startswith("cuda"):
        provenance["gpu"] = torch.cuda.get_device_name(torch.device(args.device).index)
    profile = hashlib.sha256(json.dumps([provenance, subsets, ULTRA, HF], sort_keys=True).encode()).hexdigest()[:16]
    weights = args.cache / "weights"
    weights.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=args.cache) as folder:
        root = Path(folder)
        experiments = root / "experiments"
        experiments.mkdir()
        for name in ("common.py", "arch_lib.py", "alt1_detect_cache.py", "alt2_track_offline.py"):
            (experiments / name).write_bytes(subprocess.check_output([*git, "show", f"{SOURCE_COMMIT}:experiments/{name}"]))
        subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
        subprocess.run(["git", "apply", patch], cwd=root, check=True)
        (root / "dataset").mkdir()
        (root / "dataset/AICity22_Track1_MTMC_Tracking").symlink_to(args.dataset, target_is_directory=True)
        (experiments / "weights").symlink_to(weights, target_is_directory=True)
        stats = {}
        for model in args.models:
            if model in ULTRA:
                weight_file(weights, model)
            stats[model] = {
                scene: detections(experiments, args.cache / "detections" / profile / model / scene,
                                  model, scene, frames, cameras, args)
                for scene, (frames, cameras) in subsets.items()
            }
        labels = {name: name if name.startswith("yolo") else f"{name}+nms" for name in args.models}
        run(experiments, "alt2_track_offline.py", "--scen", *subsets, "--dets", *labels.values(),
            "--trackers", "botsort", "--aic-mtsc", "--subset-from", args.models[0], "--per-camera")
        evaluated = json.loads((experiments / "results/alt2_det_tracker_grid.json").read_text())

    reference = {}
    if not args.smoke:
        for use_nms, suffix in ((False, ""), (True, "_nms")):
            path = f"experiments/results/alt2_det_tracker_grid{suffix}.json"
            reference[use_nms] = json.loads(subprocess.check_output([*git, "show", f"{SOURCE_COMMIT}:{path}"]))
    result = dict(provenance=provenance, smoke=args.smoke, models={})
    for model, label in labels.items():
        use_nms = label.endswith("+nms")
        runs = {}
        for scene in subsets:
            evaluation = evaluated[scene][label]
            observed = {key: evaluation[key] for key in (*METRICS, VIDEO_RATE)}
            cameras = {
                cam: dict(frames=stats[model][scene][cam]["frames"], fps_warm=stats[model][scene][cam]["fps_warm"],
                          **{key: values[key] for key in (*METRICS, VIDEO_RATE)})
                for cam, values in evaluation["cameras"].items()
            }
            runs[scene] = dict(observed=observed, cameras=cameras)
            if not args.smoke:
                # The reference only reports the legacy rate using annotated frames.
                original = {key: reference[use_nms][scene][label][key] for key in METRICS}
                runs[scene].update(original=original, delta={key: observed[key] - original[key] for key in METRICS})
        result["models"][model] = dict(class_agnostic_nms_iou=0.6 if use_nms else None,
                                       weights=ULTRA.get(model) or HF[model], scenarios=runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        output = Path(folder) / args.out.name
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        output.replace(args.out)


if __name__ == "__main__":
    main()
