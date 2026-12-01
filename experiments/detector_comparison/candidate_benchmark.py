"""Screen newer detectors; replay the original fixed BoT-SORT evaluation."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import platform
import subprocess
import sys

import cv2
import numpy as np
import torch

from analyze_errors import audit as identity_audit
from detect import load_detector, video_path
from evaluate import per_frame_nms, track_detections
from localization_audit import audit as box_audit, aggregate
from reproduce import SUBSET, HUB_MODELS, ULTRA, sha256

HUB = {
    **HUB_MODELS,
    "rtdetrv2-r18": ("PekingU/rtdetr_v2_r18vd", "5650961749fa93567c0d46fc7f43ea4f9e914107"),
    "dfine-m": ("ustc-community/dfine-medium-obj2coco", "e82849660b18b6eab3fbcc88c9560d844d919ab4"),
}
NATIVE = {
    "deimv2-native-s": (
        "deimv2",
        "f005f50ce565e63f6c298feccb51901a98c3d035",
        "Intellindust/DEIMv2_DINOv3_S_COCO",
        "cf0540f3f319bb8ecbe132624358a35a7beb86d5",
    ),
    "ecdet-s": (
        "edgecrafter",
        "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
        "Intellindust/ECDet_S",
        "fbfdd42c976fdbf243f63dfb0b45139dbd2f4c2d",
    ),
    "ecdet-m": (
        "edgecrafter",
        "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
        "Intellindust/ECDet_M",
        "54c80ec94b1c866ed5d5c3ad6fc6b613e47df982",
    ),
    "rtdetrv4-m": ("rtdetrv4", "55fefaaed7efe2a5f72d0a18fd4e05965e35c292", None, None),
}
# Predeclared continuous clips: include two problem cameras from the prior audit.
SCREEN = {"S02": {"c008": (501, 600), "c009": (1, 100)}, "S05": {"c020": (801, 900), "c029": (601, 700)}}
FULL = {scene: {cam: (1, count) for cam in cams} for scene, (count, cams) in SUBSET.items()}


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def native_detector(args):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from torch import nn
    from torchvision import transforms as T
    from PIL import Image

    folder, revision, repo, hubrev = NATIVE[args.model]
    root = args.upstream / folder
    assert subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == revision
    sys.path.insert(0, str(root.resolve()))
    if folder == "rtdetrv4":
        from engine.core import YAMLConfig

        cfg = YAMLConfig(
            str(root / "configs/rtv4/rtv4_hgnetv2_m_coco.yml"), resume=str(args.weights / "rtdetrv4-m.pth")
        )
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        weight = args.weights / "rtdetrv4-m.pth"
        assert sha256(weight) == "8f1bd54437e9a227dc41ff3f65986f15097a4aab27e6a4e944c845e441f27501"
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        model = cfg.model
        model.load_state_dict(checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"], strict=True)
        backbone = model.deploy()
        # The author encoder precomputes positional embeddings as plain CPU
        # tensors. Register the unchanged values so module.to(device) moves them.
        for idx in backbone.encoder.use_encoder_idx:
            name = f"pos_embed{idx}"
            value = getattr(backbone.encoder, name, None)
            if isinstance(value, torch.Tensor) and name not in backbone.encoder._buffers:
                delattr(backbone.encoder, name)
                backbone.encoder.register_buffer(name, value, persistent=False)
        postprocessor = cfg.postprocessor.deploy()

        def predict(x, sizes):
            return postprocessor(backbone(x), sizes)

        modules = (backbone, postprocessor)
    else:
        path = Path(snapshot_download(repo, revision=hubrev, allow_patterns=["*.json", "*.safetensors"]))
        cfg = json.loads((path / "config.json").read_text())
        if folder == "deimv2":
            from engine.backbone import DINOv3STAs
            from engine.deim import HybridEncoder, DEIMTransformer
            from engine.deim.postprocessor import PostProcessor

            components = dict(
                backbone=DINOv3STAs(**cfg["DINOv3STAs"]),
                encoder=HybridEncoder(**cfg["HybridEncoder"]),
                decoder=DEIMTransformer(**cfg["DEIMTransformer"]),
                postprocessor=PostProcessor(**cfg["PostProcessor"]),
            )
        else:
            from ecdetseg.engine.edgecrafter.ecvit import ViTAdapter
            from ecdetseg.engine.edgecrafter.hybrid_encoder import HybridEncoder
            from ecdetseg.engine.edgecrafter.decoder import ECTransformer
            from ecdetseg.engine.edgecrafter.postprocessor import PostProcessor

            cfg["backbone"]["skip_load_backbone"] = True
            components = dict(
                backbone=ViTAdapter(**cfg["backbone"]),
                encoder=HybridEncoder(**cfg["encoder"]),
                decoder=ECTransformer(**cfg["decoder"]),
                postprocessor=PostProcessor(**cfg["postprocessor"]),
            )
        model = nn.ModuleDict(components)
        weight = path / "model.safetensors"
        state = load_file(str(weight))
        # Safetensors stores one copy of the shared decoder constants. Restore
        # the omitted aliases from the checkpoint, then require every key.
        for name in ("up", "reg_scale"):
            outer, inner = f"decoder.{name}", f"decoder.decoder.{name}"
            if outer not in state:
                assert model.state_dict()[outer].data_ptr() == model.state_dict()[inner].data_ptr()
                state[outer] = state[inner]
        model.load_state_dict(state, strict=True)

        def predict(x, sizes):
            return model["postprocessor"](model["decoder"](model["encoder"](model["backbone"](x))), sizes)

        modules = (model,)
    for module in modules:
        module.to(args.device).eval()
    transforms = [T.Resize((640, 640)), T.ToTensor()]
    if folder != "rtdetrv4":
        transforms.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    prep = T.Compose(transforms)

    @torch.inference_mode()
    def detect(frames):
        x = torch.stack([prep(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))) for frame in frames]).to(
            args.device
        )
        sizes = torch.tensor([[f.shape[1], f.shape[0]] for f in frames], device=args.device)
        with torch.autocast(
            device_type=args.device.split(":")[0], dtype=torch.float16, enabled=args.dtype == "float16"
        ):
            result = predict(x, sizes)
        if isinstance(result, tuple):
            result = [dict(labels=l, boxes=b, scores=s) for l, b, s in zip(*result)]
        rows = []
        for item in result:
            # Native deploy outputs contiguous 0-based COCO class indices.
            labels = item["labels"].cpu().numpy()
            scores = item["scores"].float().cpu().numpy()
            boxes = item["boxes"].float().cpu().numpy()
            assert np.isfinite(boxes).all() and np.isfinite(scores).all()
            keep = np.isin(labels, [2, 5, 7]) & (scores >= 0.1)
            boxes = boxes[keep]
            rows.append(np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2], scores[keep], labels[keep]])
        return rows

    return detect, dict(repo=repo, hub_revision=hubrev, upstream_revision=revision, weight_sha256=sha256(weight))


def detector(args):
    if args.model in NATIVE:
        return native_detector(args)
    if args.model.startswith("yolo26x"):
        from ultralytics import YOLO

        weight = args.weights / "yolo26x.pt"
        assert sha256(weight) == ULTRA["yolo26x"]
        model = YOLO(weight)

        def detect(frames):
            result = model.predict(
                frames,
                imgsz=640,
                conf=0.1,
                classes=[2, 5, 7],
                device=args.device,
                quantize=16 if args.dtype == "float16" else 32,
                nms=args.model != "yolo26x-o2o",
                verbose=False,
            )
            output = []
            for r in result:
                b = r.boxes
                coords = b.xyxy.float().cpu().numpy()
                output.append(
                    np.c_[
                        coords[:, :2], coords[:, 2:] - coords[:, :2], b.conf.float().cpu().numpy(), b.cls.cpu().numpy()
                    ]
                )
            return output

        return detect, dict(weight_sha256=sha256(weight), one_to_one=args.model == "yolo26x-o2o")
    reference, revision = HUB[args.model]
    return load_detector(
        SimpleNamespace(revision=revision, reference=reference, det=args.model, device=args.device),
        getattr(torch, args.dtype),
    ), dict(repo=reference, hub_revision=revision)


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
                assert ok, (scene, camera, index)
                frames.append(im)
            decoded = perf_counter() - t
            t = perf_counter()
            values = detect(frames)
            synchronize(args.device)
            inference = perf_counter() - t
            assert len(values) == len(frames)
            for index, boxes in zip(range(first, first + len(frames)), values):
                assert np.isfinite(boxes).all()
                rows.extend([index - start + 1, *b] for b in boxes)
            count += len(frames)
            durations.append([len(frames), decoded, inference])
    finally:
        cap.release()
    assert count == end - start + 1
    return np.asarray(rows, np.float32).reshape(-1, 7), durations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=["screen", "full", "smoke"], default="screen")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--batch", type=int, default=8)
    replay = p.add_mutually_exclusive_group()
    replay.add_argument("--reuse-archive", type=Path)
    replay.add_argument(
        "--reuse-cache", type=Path, help="Replay a completed model directory with result.json and .npy files"
    )
    args = p.parse_args()
    if not (args.reuse_cache or args.reuse_archive) and (args.upstream is None or args.weights is None):
        p.error("new inference requires --upstream and --weights")
    if args.reuse_cache and args.reuse_cache.resolve() == args.out.resolve():
        p.error("replay requires a separate output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    windows = FULL if args.scope == "full" else SCREEN if args.scope == "screen" else {"S02": {"c009": (1, 16)}}
    report = dict(
        model=args.model,
        scope=args.scope,
        windows=windows,
        device=args.device,
        dtype=args.dtype,
        batch=args.batch,
        torch=torch.__version__,
        platform=platform.platform(),
        mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        camera_results={},
        input_sha256={},
    )
    if args.device.startswith("cuda"):
        report["gpu"] = torch.cuda.get_device_name()
    if args.reuse_cache:
        source = json.loads((args.reuse_cache / "result.json").read_text())
        if (
            source["model"] != args.model
            or source["scope"] != args.scope
            or source["windows"] != json.loads(json.dumps(windows))
            or "selected_nms" not in source
        ):
            raise ValueError("Cache model, scope, and windows must match a completed benchmark")
        report["archive"] = str(args.reuse_cache)
        report["weights"] = source.get("weights")
        infer = None
    elif args.reuse_archive:
        report["archive"] = str(args.reuse_archive)
        infer = None
    else:
        infer, report["weights"] = detector(args)
    settings = [None, 0.4, 0.6]
    # Preserve each window immediately; subsequent evaluation is inexpensive and replayable.
    for scene, cams in windows.items():
        for camera, (start, end) in cams.items():
            key = scene + "/" + camera
            frames = end - start + 1
            dest = args.out / f"{scene}_{camera}.npy"
            if args.reuse_cache:
                raw = args.reuse_cache / dest.name
                if sha256(raw) != source["input_sha256"][key]:
                    raise ValueError(f"Cache checksum mismatch: {raw}")
                boxes, durations = np.load(raw, allow_pickle=False), []
            elif infer is None:
                (raw,) = args.reuse_archive.glob(f"detections/*/{args.model}/{scene}/{scene}_{camera}.npy")
                boxes = np.load(raw)
                boxes = boxes[(boxes[:, 0] >= start) & (boxes[:, 0] <= end)].copy()
                boxes[:, 0] -= start - 1
                durations = []
            else:
                boxes, durations = cache_window(infer, args, scene, camera, start, end)
            np.save(dest, boxes)
            report["input_sha256"][key] = sha256(dest)
            gt = np.loadtxt(args.dataset / "validation" / scene / camera / "gt/gt.txt", delimiter=",", ndmin=2)[:, :6]
            gt = gt[(gt[:, 0] >= start) & (gt[:, 0] <= end)].copy()
            gt[:, 0] -= start - 1
            assert len(gt) > 0
            if args.scope == "smoke" and not len(boxes):
                raise ValueError("No vehicle predictions on positive smoke clip")
            warm = np.asarray(durations[4:]) if len(durations) > 4 else None
            fps = float(warm[:, 0].sum() / warm[:, 1:].sum()) if warm is not None else None
            scores = {}
            for setting in settings:
                t = perf_counter()
                filtered = boxes if setting is None else per_frame_nms(boxes, setting)
                nms_time = perf_counter() - t
                t = perf_counter()
                tracks = track_detections(filtered, frames)
                track_time = perf_counter() - t
                diag = identity_audit(tracks, gt, filtered)
                scores[str(setting)] = dict(
                    idf1=diag["idf1"],
                    num_switches=diag["num_switches"],
                    num_misses=diag["num_misses"],
                    num_false_positives=diag["num_false_positives"],
                    box_audit=box_audit(filtered, gt),
                    nms_seconds=nms_time,
                    tracking_seconds=track_time,
                )
            report["camera_results"][key] = dict(
                frames=frames, detector_warm_fps=fps, timings=durations, settings=scores
            )
            if args.scope == "smoke" and scores["0.4"]["box_audit"]["counts"]["all/hits_0.30"] == 0:
                raise ValueError("No annotated vehicle matched in the smoke clip")
            (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(args.model, key, "fps", fps, "IDF1", {k: v["idf1"] for k, v in scores.items()}, flush=True)
    report["split_metrics"] = {}
    for setting in map(str, settings):
        report["split_metrics"][setting] = {}
        for scene in windows:
            rows = [
                v["settings"][setting] for key, v in report["camera_results"].items() if key.startswith(scene + "/")
            ]
            report["split_metrics"][setting][scene] = dict(
                idf1=float(np.mean([r["idf1"] for r in rows])), **aggregate([r["box_audit"] for r in rows])
            )
    report["selected_nms"] = max(map(str, settings), key=lambda k: report["split_metrics"][k]["S02"]["idf1"])
    (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
