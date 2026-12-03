"""Encode indexed vehicle crops using pinned public or local Re-ID weights."""

import collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

MODELS = {
    "siglip2_b": ("google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"),
    "siglip2_b_384": ("google/siglip2-base-patch16-384", "f775b65a79762255128c981547af89addcfe0f88"),
    "dinov3_b": ("timm/vit_base_patch16_dinov3.lvd1689m", "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"),
    "clipreid_pt_c05": ("occurra/vehicle_vit_clip_reid", "44e911547f3949c621091ef44305a1f8dcbea4e3"),
    "siglip2_reid": ("occurra/vehicle_reid_siglip2_naflex_512d", "643113dadc18d2b5ad4ff4d7647982542151c4ed"),
    "siglip2_reid_torch": ("occurra/vehicle_reid_siglip2_naflex_512d", "643113dadc18d2b5ad4ff4d7647982542151c4ed"),
}
TRAINABLE = {
    "siglip2_b": "ft_siglip2b_s134",
    "clipreid_pt_c05": "ft_clipreid_s134",
    "siglip2_b_384": "ft_siglip2b384_s134",
    "dinov3_b": "ft_dinov3b_timm_s134",
}
FINE_TUNED = tuple(TRAINABLE.values())

CLIPN = (np.array([0.48145466, 0.4578275, 0.40821073], np.float32), np.array([0.26862954, 0.26130258, 0.27577711], np.float32))
HALF = (np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32))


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
    def __init__(self, revision=None):
        super().__init__()
        from huggingface_hub import hf_hub_download

        sd = torch.load(hf_hub_download("occurra/vehicle_vit_clip_reid", "vehicle_vit_clip_reid.pth", revision=revision),
                        map_location="cpu", weights_only=True)
        self.vit = _ClipViT()
        self.vit.load_state_dict({k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")})
        self.blocks = self.vit.transformer.resblocks  # Keep blocks.* keys compatible with saved checkpoints.

    def forward(self, x):
        cls, proj = self.vit(x)
        return torch.cat([cls, proj], 1)


class _HFImageTower(torch.nn.Module):
    """SigLIP2 image tower with checkpoint-compatible module names."""

    def __init__(self, repo, revision):
        super().__init__()
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(repo, revision=revision)
        self.blocks = self.m.vision_model.encoder.layers

    def forward(self, x):
        e = self.m.get_image_features(pixel_values=x)
        return e.pooler_output if hasattr(e, "pooler_output") else e


def build_backbone(name, revision):
    if name in ("siglip2_b", "siglip2_b_384"):
        return _HFImageTower(MODELS[name][0], revision), 384 if name.endswith("_384") else 256, HALF
    if name == "dinov3_b":
        import timm

        repo, pinned = MODELS[name]
        model = timm.create_model(f"hf-hub:{repo}@{revision or pinned}", pretrained=True, num_classes=0)
        config = timm.data.resolve_model_data_config(model)
        return model, config["input_size"][-1], (np.array(config["mean"], np.float32),
                                                 np.array(config["std"], np.float32))
    if name in ("clipreid_pt", "clipreid_pt_c05"):
        return _ClipReID(revision=revision), 256, HALF if name.endswith("_c05") else CLIPN
    raise ValueError(f"Unsupported checkpoint backbone: {name}")


def build_embedder(name, device, dtype, weights):
    if name == "siglip2_reid":
        return build_onnx(device)
    if name == "siglip2_reid_torch":
        return build_reid_torch(device, dtype)

    if name in FINE_TUNED:
        checkpoint = torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True)
        model, size, norm = build_backbone(checkpoint["base"], revision=checkpoint.get("revision"))
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model, size, norm = build_backbone(name, MODELS[name][1])
    model = model.to(device, dtype).eval()

    @torch.inference_mode()
    def encode(images):
        features = model(to_tensor(images, size, norm).to(device, dtype))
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


def encode_scene(encode, crops, rows, batch_size):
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
        raise ValueError("Non-finite crop embeddings")
    return features
