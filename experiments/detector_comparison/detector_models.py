"""Load pinned pretrained detector checkpoints behind a common box-array interface.

Each adapter returns one box array per input frame in xywh, score, COCO-class
format plus checkpoint provenance. The benchmark owns timing, NMS, and scoring.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from detect import VEHICLE_CLASSES, load_detector
from reproduce import HUB_MODELS, ULTRA, sha256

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

BENCHMARK_MODELS = (
    "yolo26x",
    "rtdetrv2-r50",
    "dfine-x",
    "yolo26x-o2o",
    "rtdetrv2-r18",
    "dfine-m",
    "deimv2-native-s",
    "ecdet-s",
    "ecdet-m",
    "rtdetrv4-m",
)

SUPPORTED_MODELS = sorted(set(BENCHMARK_MODELS) | HUB.keys())


def native_detector(args):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from torch import nn
    from torchvision import transforms as T
    from PIL import Image

    folder, revision, repo, hubrev = NATIVE[args.model]
    root = args.upstream / folder
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"{folder}: expected upstream revision {revision}, got {actual}")
    # Run one model per process: DEIMv2 and RT-DETRv4 both use an engine package.
    sys.path.insert(0, str(root.resolve()))
    if folder == "rtdetrv4":
        from engine.core import YAMLConfig

        cfg = YAMLConfig(
            str(root / "configs/rtv4/rtv4_hgnetv2_m_coco.yml"), resume=str(args.weights / "rtdetrv4-m.pth")
        )
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        weight = args.weights / "rtdetrv4-m.pth"
        if sha256(weight) != "8f1bd54437e9a227dc41ff3f65986f15097a4aab27e6a4e944c845e441f27501":
            raise ValueError(f"Checkpoint checksum mismatch: {weight}")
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
                if model.state_dict()[outer].data_ptr() != model.state_dict()[inner].data_ptr():
                    raise ValueError(f"Checkpoint alias is not shared: {outer}, {inner}")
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
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError("Non-finite detector boxes or scores")
            keep = np.isin(labels, list(VEHICLE_CLASSES.values())) & (scores >= 0.1)
            boxes = boxes[keep]
            rows.append(np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2], scores[keep], labels[keep]])
        return rows

    return detect, dict(repo=repo, hub_revision=hubrev, upstream_revision=revision, weight_sha256=sha256(weight))


def build_detector(args):
    if args.model in NATIVE:
        return native_detector(args)
    if args.model.startswith("yolo26x"):
        from ultralytics import YOLO

        weight = args.weights / "yolo26x.pt"
        if sha256(weight) != ULTRA["yolo26x"]:
            raise ValueError(f"Checkpoint checksum mismatch: {weight}")
        model = YOLO(weight)

        def detect(frames):
            result = model.predict(
                frames,
                imgsz=640,
                conf=0.1,
                classes=list(VEHICLE_CLASSES.values()),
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
