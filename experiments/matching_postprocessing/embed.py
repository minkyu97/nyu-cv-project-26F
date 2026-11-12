"""Encode indexed vehicle crops using pinned public or local Re-ID weights."""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

MODELS = {
    "dinov2_s": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    "siglip2_b": ("google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"),
    "clipreid_pt_c05": ("occurra/vehicle_vit_clip_reid", "44e911547f3949c621091ef44305a1f8dcbea4e3"),
    "siglip2_reid": ("occurra/vehicle_reid_siglip2_naflex_512d", "643113dadc18d2b5ad4ff4d7647982542151c4ed"),
    "siglip2_reid_torch": ("occurra/vehicle_reid_siglip2_naflex_512d", "643113dadc18d2b5ad4ff4d7647982542151c4ed"),
    "siglip2_b_naflex": ("google/siglip2-base-patch16-naflex", "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"),
}
FINE_TUNED = ("ft_siglip2b_s134", "ft_clipreid_s134")

CLIPN = (np.array([0.48145466, 0.4578275, 0.40821073], np.float32), np.array([0.26862954, 0.26130258, 0.27577711], np.float32))
HALF = (np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32))
IMAGENET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))


def to_tensor(imgs, size, norm):
    arr = np.stack([np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255.0 for im in imgs])
    arr = (arr - norm[0]) / norm[1]
    return torch.from_numpy(arr.transpose(0, 3, 1, 2).copy())


class _QuickGELU(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class _ResBlock(torch.nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(d, h)
        self.ln_1 = torch.nn.LayerNorm(d)
        self.mlp = torch.nn.Sequential(collections.OrderedDict(
            c_fc=torch.nn.Linear(d, 4 * d), gelu=_QuickGELU(), c_proj=torch.nn.Linear(4 * d, d)))
        self.ln_2 = torch.nn.LayerNorm(d)

    def forward(self, x):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class _ClipViT(torch.nn.Module):
    """OpenAI CLIP VisionTransformer layout, so CLIP-ReID's `image_encoder.*` weights load with strict=True."""

    def __init__(self, width=768, layers=12, heads=12, patch=16, grid=16, out=512):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, width, patch, patch, bias=False)
        self.class_embedding = torch.nn.Parameter(torch.zeros(width))
        self.positional_embedding = torch.nn.Parameter(torch.zeros(grid * grid + 1, width))
        self.ln_pre = torch.nn.LayerNorm(width)
        self.transformer = torch.nn.Module()
        self.transformer.resblocks = torch.nn.Sequential(*[_ResBlock(width, heads) for _ in range(layers)])
        self.ln_post = torch.nn.LayerNorm(width)
        self.proj = torch.nn.Parameter(torch.zeros(width, out))

    def forward(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], 1) + self.positional_embedding.to(x.dtype)
        x = self.transformer.resblocks(self.ln_pre(x).transpose(0, 1)).transpose(0, 1)
        cls = self.ln_post(x[:, 0])
        return cls, cls @ self.proj


class _ClipReID(torch.nn.Module):
    def __init__(self, proj_only=False, revision=None):
        super().__init__()
        from huggingface_hub import hf_hub_download

        sd = torch.load(hf_hub_download("occurra/vehicle_vit_clip_reid", "vehicle_vit_clip_reid.pth", revision=revision),
                        map_location="cpu", weights_only=True)
        self.vit = _ClipViT()
        self.vit.load_state_dict({k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")})
        self.proj_only = proj_only
        self.blocks = self.vit.transformer.resblocks  # exposed for partial fine-tuning

    def forward(self, x):
        cls, proj = self.vit(x)
        return proj if self.proj_only else torch.cat([cls, proj], 1)


class _HFImageTower(torch.nn.Module):
    """CLIP / SigLIP2 image embedding via get_image_features."""

    def __init__(self, repo, kind, revision=None):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.m = CLIPModel.from_pretrained(repo) if kind == "clip" else AutoModel.from_pretrained(repo, revision=revision)
        enc = self.m.vision_model.encoder
        self.blocks = enc.layers

    def forward(self, x):
        e = self.m.get_image_features(pixel_values=x)
        return e.pooler_output if hasattr(e, "pooler_output") else e


def build_backbone(name, revision):
    if name == "siglip2_b":
        return _HFImageTower(MODELS[name][0], "siglip", revision=revision), HALF
    if name in ("clipreid_pt", "clipreid_pt_c05"):
        return _ClipReID(revision=revision), HALF if name.endswith("_c05") else CLIPN
    raise ValueError(f"Unsupported checkpoint backbone: {name}")


def build_embedder(name, device, dtype, weights):
    if name == "dinov2_s":
        return build_dinov2(device, dtype)
    if name == "siglip2_reid":
        return build_onnx(device)
    if name == "siglip2_reid_torch":
        return build_reid_torch(device, dtype)
    if name == "siglip2_b_naflex":
        return build_naflex(device, dtype)

    if name in FINE_TUNED:
        checkpoint = torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True)
        model, norm = build_backbone(checkpoint["base"], revision=None)
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model, norm = build_backbone(name, MODELS[name][1])
    model = model.to(device, dtype).eval()

    @torch.inference_mode()
    def encode(images):
        features = model(to_tensor(images, 256, norm).to(device, dtype))
        return torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy()

    return encode


def build_dinov2(device, dtype):
    from transformers import AutoModel

    repo, revision = MODELS["dinov2_s"]
    model = AutoModel.from_pretrained(repo, revision=revision).to(device, dtype).eval()

    @torch.inference_mode()
    def encode(images):
        pixels = to_tensor(images, 224, IMAGENET).to(device, dtype)
        cls = model(pixel_values=pixels).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls.float(), dim=1).cpu().numpy()

    return encode


def build_naflex(device, dtype):
    from transformers import AutoImageProcessor, AutoModel

    repo, revision = MODELS["siglip2_b_naflex"]
    processor = AutoImageProcessor.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).to(device, dtype).eval()

    @torch.inference_mode()
    def encode(images):
        # NaFlex preserves the crop aspect ratio within a fixed patch budget.
        batch = processor(images=images, max_num_patches=256, return_tensors="pt")
        features = model.get_image_features(
            pixel_values=batch["pixel_values"].to(device, dtype),
            pixel_attention_mask=batch["pixel_attention_mask"].to(device),
            spatial_shapes=batch["spatial_shapes"].to(device),
        ).pooler_output
        return torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy()

    return encode


def reid_processor():
    from transformers import Siglip2ImageProcessor

    return Siglip2ImageProcessor(max_num_patches=256, patch_size=16, image_mean=[0.5] * 3,
                                 image_std=[0.5] * 3, resample=Image.BILINEAR)


def build_reid_torch(device, dtype):
    from huggingface_hub import hf_hub_download
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    repo, revision = MODELS["siglip2_reid_torch"]
    path = hf_hub_download(repo, "vehicle_reid_siglip2_naflex_512d.pth", revision=revision)
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    backbone = Siglip2VisionModel(Siglip2VisionConfig.from_dict(bundle["config"]))
    # The published bundle includes the enclosing vision_model module in its keys.
    backbone.load_state_dict({key.removeprefix("vision_model."): value
                              for key, value in bundle["backbone"].items()}, strict=True)
    backbone = backbone.to(device, dtype).eval()
    scale, shift, weight, bias = (bundle[key].to(device) for key in
                                  ("neck_scale", "neck_shift", "proj_weight", "proj_bias"))
    processor = reid_processor()

    @torch.inference_mode()
    def encode(images):
        batch = processor(images=images, return_tensors="pt").to(device)
        batch["pixel_values"] = batch["pixel_values"].to(dtype)
        pooled = backbone(**batch).pooler_output.float()
        neck = torch.nn.functional.normalize(pooled * scale + shift, dim=1)
        features = torch.nn.functional.linear(neck, weight, bias)
        return torch.nn.functional.normalize(features, dim=1).cpu().numpy()

    return encode


def build_onnx(device):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda"):
        ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    repo, revision = MODELS["siglip2_reid"]
    path = hf_hub_download(repo, "vehicle_reid_siglip2_naflex_512d.onnx", revision=revision)
    session = ort.InferenceSession(path, providers=providers)
    if session.get_providers()[0] != providers[0]:
        raise ValueError(f"Could not start the requested ONNX provider: {providers[0]}")
    processor = reid_processor()

    def encode(images):
        batch = processor(images=images, return_tensors="np")
        features = session.run(None, {"pixel_values": batch["pixel_values"].astype(np.float32),
                                      "pixel_attention_mask": batch["pixel_attention_mask"].astype(np.int64),
                                      "spatial_shapes": batch["spatial_shapes"].astype(np.int64)})[0]
        return features / np.linalg.norm(features, axis=1, keepdims=True)

    return encode


def encode_scene(encode, crops, scene, batch_size):
    rows = json.loads((crops / f"index_{scene}.json").read_text())
    batches = []

    def load(row):
        with Image.open(crops / row["path"]) as image:
            return image.convert("RGB")

    # Embedding rows must stay in exactly the same order as the crop index.
    with ThreadPoolExecutor(8) as pool:
        for offset in range(0, len(rows), batch_size):
            images = list(pool.map(load, rows[offset:offset + batch_size]))
            batches.append(encode(images))
    features = np.concatenate(batches).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f"{scene}: non-finite embeddings")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--model", choices=[*MODELS, *FINE_TUNED], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", choices=["float16", "float32"], required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.5)
    encode = build_embedder(args.model, args.device, getattr(torch, args.dtype), args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in args.scenes:
        start = time.perf_counter()
        features = encode_scene(encode, args.crops, scene, args.batch_size)
        elapsed = time.perf_counter() - start
        np.save(args.out / f"{args.model}_{scene}.npy", features)
        print(f"{args.model} {scene}: {features.shape} in {elapsed:.1f}s ({len(features) / elapsed:.0f} crops/s)", flush=True)


if __name__ == "__main__":
    main()
