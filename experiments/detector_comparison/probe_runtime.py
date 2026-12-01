"""Measure CPU preprocessing and investigate DEIM and tracker-confirmation failures."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForObjectDetection, AutoProcessor

from reproduce import HUB_MODELS


def frames_at(path, indices):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index - 1)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} from {path}")
            frames.append(frame)
    finally:
        capture.release()
    return frames


def profile_preprocessing(model_name, frames):
    """Exclude decoding and model inference; discard the first processor warmup."""
    reference, revision = HUB_MODELS[model_name]
    processor = AutoProcessor.from_pretrained(reference, revision=revision)
    rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
    rows = []
    for step in range(5):
        start = perf_counter()
        inputs = processor(images=rgb, return_tensors="pt", device="cpu")
        elapsed = perf_counter() - start
        if step:
            rows.append(elapsed)
    milliseconds = float(np.mean(rows) * 1000 / len(frames))
    return dict(processor=type(processor).__name__, cpu_preprocess_ms=milliseconds,
                preprocess_only_fps=1000 / milliseconds,
                input_shape=list(inputs["pixel_values"].shape), torch_threads=torch.get_num_threads())


def deim_probe(frames, device="cpu"):
    """Change normalization/output stages while keeping the checkpoint fixed."""
    reference, revision = HUB_MODELS["deimv2-s"]
    original = AutoConfig.from_pretrained(reference, revision=revision)
    processor = AutoProcessor.from_pretrained(reference, revision=revision)
    images = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
    result = {}
    for indices in (None, [4, 8, 12]):
        config = copy.deepcopy(original)
        if indices:
            config.backbone_config.out_features = [f"stage{i}" for i in indices]
            config.backbone_config.out_indices = indices
        model, loading = AutoModelForObjectDetection.from_pretrained(
            reference, revision=revision, config=config, dtype=torch.float32,
            output_loading_info=True)
        model.to(device).eval()
        for normalize in (True, False):
            inputs = processor(images=images, do_normalize=normalize, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model(**inputs)
            detected = processor.post_process_object_detection(
                output, threshold=0.01, target_sizes=[frame.shape[:2] for frame in frames])
            labels = Counter()
            maxima = []
            for row in detected:
                labels.update(model.config.id2label[int(x)] for x in row["labels"][row["scores"] >= 0.25])
                maxima.append(float(row["scores"].max()) if len(row["scores"]) else 0)
            key = f"indices={indices or original.backbone_config.out_indices},normalize={normalize}"
            result[key] = dict(top_score=maxima, labels_above025=dict(labels),
                               missing_keys=len(loading["missing_keys"]),
                               unexpected_keys=len(loading["unexpected_keys"]))
        del model
        torch.cuda.empty_cache()
    return result


def tracker_confirmation(directory):
    """Separate delayed output confirmation from successful recovery of an old ID."""
    from tracker_robustness import BOOSTTRACK_REVISION, replay

    revision = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if revision != BOOSTTRACK_REVISION:
        raise ValueError(f"BoostTrack checkout must be at {BOOSTTRACK_REVISION}")
    sys.path.insert(0, str(directory.resolve()))
    from default_settings import GeneralSettings

    boxes = np.array([[frame, 100, 100, 80, 40, .95, 2] for frame in range(1, 201)
                      if not 100 <= frame < 145], np.float32)
    result = {}
    for min_hits in (3, 1):
        GeneralSettings.values["min_hits"] = min_hits
        tracks = replay(boxes, 200, dict(tracker_name="boosttrack++"))
        before = tracks[tracks[:, 0] == 99]
        after = tracks[tracks[:, 0] >= 145]
        result[f"boosttrack-min_hits{min_hits}"] = dict(
            last_id_before_gap=int(before[0, 1]), first_emitted_frame_after_gap=int(after[0, 0]),
            id_after_gap=int(after[0, 1]), frames_until_output_inclusive=int(after[0, 0] - 144))
    result["protocol"] = dict(gap=[100, 144], detections_resume_at=145, stationary_box=True,
                              boosttrack_revision=revision)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preprocessor-only", action="store_true")
    mode.add_argument("--deim-only", action="store_true")
    mode.add_argument("--tracker-confirmation-dir", type=Path)
    parser.add_argument("--deim-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--camera", default="S05/c029")
    parser.add_argument("--frames", type=int, nargs="+", default=[100, 200, 300, 400, 500, 600, 700, 800])
    args = parser.parse_args()
    if not args.tracker_confirmation_dir and args.dataset is None:
        parser.error("--dataset is required for video-based probes")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tracker_confirmation_dir:
        result = tracker_confirmation(args.tracker_confirmation_dir)
        (args.out / "tracker-confirmation.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return
    path = args.dataset / "validation" / args.camera / "vdo.avi"
    frames = frames_at(path, args.frames)
    if args.deim_only:
        result = deim_probe(frames, args.deim_device)
        (args.out / "deim-config-probe.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return
    if args.preprocessor_only:
        result = {name: profile_preprocessing(name, frames) for name in
                  ("rfdetr-s", "rfdetr-m", "rtdetrv2-r50", "dfine-x")}
        (args.out / "preprocessor-probes.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return


if __name__ == "__main__":
    main()
