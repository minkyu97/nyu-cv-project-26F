"""Image embeddings of the three Re-ID models compared (no training): build(name) -> fn(list of BGR crops) -> (N, D)
L2-normalised float32 array.

  siglip2_b     google/siglip2-base-patch16-256, generic image embedding (768-d)
  clipreid      CLIP-ReID ViT-B/16 trained on VeRi-776 (occurra/vehicle_vit_clip_reid .pth), run natively in PyTorch:
                CLS token (768) concatenated with the projection (512) = 1280-d, input 256 x 256, mean / std 0.5
  siglip2_reid  SigLIP2-NaFlex vehicle Re-ID (occurra/vehicle_reid_siglip2_naflex_512d, ONNX, 512-d); training data not
                disclosed, so used as a reference only
Preprocessing: RGB, bicubic resize to a square input (PIL). The PyTorch models run in fp16 by default (build(name, fp16=False)
runs them in fp32); the ONNX model is an fp32 graph and always runs in fp32.
"""
import collections

import cv2
import numpy as np
import torch
from PIL import Image

MODELS = ("siglip2_b", "clipreid", "siglip2_reid")
HALF = (np.full(3, 0.5, np.float32), np.full(3, 0.5, np.float32))


def _to_pil(crops_bgr):
    return [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr]


def _to_tensor(imgs, size, norm):
    arr = np.stack([np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255.0 for im in imgs])
    arr = (arr - norm[0]) / norm[1]
    return torch.from_numpy(arr.transpose(0, 3, 1, 2).copy())


# ── CLIP-ReID (OpenAI CLIP ViT-B/16 layout, so the image_encoder.* weights load with strict=True) ─────────────────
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
    def __init__(self):
        super().__init__()
        from huggingface_hub import hf_hub_download

        sd = torch.load(hf_hub_download("occurra/vehicle_vit_clip_reid", "vehicle_vit_clip_reid.pth"), map_location="cpu", weights_only=True)
        self.vit = _ClipViT()
        self.vit.load_state_dict({k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")})

    def forward(self, x):
        cls, proj = self.vit(x)
        return torch.cat([cls, proj], 1)


class _SigLIP2(torch.nn.Module):
    def __init__(self, repo="google/siglip2-base-patch16-256"):
        super().__init__()
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(repo)

    def forward(self, x):
        e = self.m.get_image_features(pixel_values=x)
        return e.pooler_output if hasattr(e, "pooler_output") else e


# ── builders ────────────────────────────────────────────────────────────────────────────────────────────────────
def _torch_embedder(module, size, norm, dtype=torch.float16, dev="cuda", bs=64):
    module = module.to(dev, dtype).eval()

    @torch.inference_mode()
    def embed(crops_bgr):
        out = []
        for i in range(0, len(crops_bgr), bs):
            e = module(_to_tensor(_to_pil(crops_bgr[i:i + bs]), size, norm).to(dev, dtype))
            out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)
    return embed


def _siglip2_reid_embedder(bs=64):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import Siglip2ImageProcessor

    ort.preload_dlls()  # CUDA / cuDNN libraries of the installed torch wheel
    sess = ort.InferenceSession(hf_hub_download("occurra/vehicle_reid_siglip2_naflex_512d", "vehicle_reid_siglip2_naflex_512d.onnx"),
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    proc = Siglip2ImageProcessor(max_num_patches=256, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=Image.BILINEAR)

    def embed(crops_bgr):
        out = []
        for i in range(0, len(crops_bgr), bs):
            b = proc(images=_to_pil(crops_bgr[i:i + bs]), return_tensors="np")
            e = sess.run(None, {"pixel_values": b["pixel_values"].astype(np.float32),
                                "pixel_attention_mask": b["pixel_attention_mask"].astype(np.int64),
                                "spatial_shapes": b["spatial_shapes"].astype(np.int64)})[0]
            out.append((e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)
    return embed


def build(name, fp16=True):
    """fp16 applies to the PyTorch models only."""
    dtype = torch.float16 if fp16 else torch.float32
    if name == "siglip2_b":
        return _torch_embedder(_SigLIP2(), 256, HALF, dtype)
    if name == "clipreid":
        return _torch_embedder(_ClipReID(), 256, HALF, dtype)
    if name == "siglip2_reid":
        return _siglip2_reid_embedder()
    raise ValueError(name)
