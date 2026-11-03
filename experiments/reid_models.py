"""Re-ID embedding backbones shared by the experiments (exp4b, alt3 fine-tuning) and the end-to-end arch_* scripts.

build_backbone(name) -> (torch module mapping a normalized (B,3,S,S) tensor to (B,D) features, input size S, norm)
build(name)          -> fn(list[PIL.Image]) -> L2-normalized np.ndarray (B, D)

Names
  dinov2_s / dinov2_b / dinov2_b_gem : facebook/dinov2-{small,base} (CLS / GeM over patches), generic self-supervised
  dinov3_s / dinov3_b / dinov3_l     : facebook/dinov3-vit{s,b,l}16-pretrain-lvd1689m CLS token (gated, DINOv3 License)
  dinov3_b_gem / dinov3_b_cat        : ViT-B/16 GeM over patch tokens / CLS + mean patch (registers skipped)
  clip_b16                           : openai/clip-vit-base-patch16 image embedding, generic language-aligned
  siglip2_b                          : google/siglip2-base-patch16-256 image embedding, generic (2025)
  pe_core_b                          : Meta Perception Encoder core ViT-B/16 (timm vit_pe_core_base_patch16_224.fb), generic (2025)
  clipreid_pt[_proj|_c05]            : CLIP-ReID ViT-B/16 trained on VeRi-776, run natively (concat CLS 768 + proj 512)
  clipreid_veri                      : same model, ONNX export (512-d)
  siglip2_reid                       : SigLIP2-NaFlex vehicle ReID, ONNX (training data undisclosed)
  ft_<tag>                           : backbone fine-tuned by alt3_reid_finetune.py, loaded from weights/ft_<tag>.pt
"""
import collections
import os

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
IMNET = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))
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
    def __init__(self, proj_only=False):
        super().__init__()
        from huggingface_hub import hf_hub_download

        sd = torch.load(hf_hub_download("occurra/vehicle_vit_clip_reid", "vehicle_vit_clip_reid.pth"),
                        map_location="cpu", weights_only=True)
        self.vit = _ClipViT()
        self.vit.load_state_dict({k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")})
        self.proj_only = proj_only
        self.blocks = self.vit.transformer.resblocks  # exposed for partial fine-tuning

    def forward(self, x):
        cls, proj = self.vit(x)
        return proj if self.proj_only else torch.cat([cls, proj], 1)


class _Dino(torch.nn.Module):
    def __init__(self, repo, gem):
        super().__init__()
        from transformers import AutoModel

        self.m, self.gem = AutoModel.from_pretrained(repo), gem
        self.blocks = self.m.encoder.layer

    def forward(self, x):
        h = self.m(pixel_values=x).last_hidden_state
        if self.gem:
            return h[:, 1:].float().clamp(min=1e-6).pow(3).mean(1).pow(1 / 3)
        return self.m.layernorm(h[:, 0])


class _Dino3(torch.nn.Module):
    """DINOv3 ViT via transformers DINOv3ViTModel; last_hidden_state is already final-normed.
    Token layout: [CLS, 4 registers, patches]."""

    def __init__(self, repo, pool):
        super().__init__()
        from transformers import AutoModel

        self.m, self.pool = AutoModel.from_pretrained(repo), pool
        self.skip = 1 + self.m.config.num_register_tokens
        n = self.m.config.num_hidden_layers
        self.blocks = next(x for x in self.m.modules() if isinstance(x, torch.nn.ModuleList) and len(x) == n)

    def forward(self, x):
        h = self.m(pixel_values=x).last_hidden_state
        if self.pool == "gem":
            return h[:, self.skip:].float().clamp(min=1e-6).pow(3).mean(1).pow(1 / 3)
        if self.pool == "cat":
            return torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1)
        return h[:, 0]


class _HFImageTower(torch.nn.Module):
    """CLIP / SigLIP2 image embedding via get_image_features."""

    def __init__(self, repo, kind):
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.m = CLIPModel.from_pretrained(repo) if kind == "clip" else AutoModel.from_pretrained(repo)
        enc = self.m.vision_model.encoder
        self.blocks = enc.layers

    def forward(self, x):
        e = self.m.get_image_features(pixel_values=x)
        return e.pooler_output if hasattr(e, "pooler_output") else e


class _Timm(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        import timm

        self.m = timm.create_model(name, pretrained=True, num_classes=0)
        self.blocks = self.m.blocks

    def forward(self, x):
        return self.m(x)


def build_backbone(name):
    """-> (module, input size, normalization) for the trainable torch backbones."""
    if name.startswith("dinov2"):
        return _Dino("facebook/dinov2-small" if name == "dinov2_s" else "facebook/dinov2-base", name.endswith("gem")), 224, IMNET
    if name.startswith("dinov3"):
        size = {"s": "vits16", "b": "vitb16", "l": "vitl16"}[name.split("_")[1]]
        pool = name.split("_")[2] if name.count("_") == 2 else "cls"
        return _Dino3(f"facebook/dinov3-{size}-pretrain-lvd1689m", pool), 224, IMNET
    if name.startswith("clipreid_pt"):
        return _ClipReID(proj_only=name.endswith("_proj")), 256, HALF if name.endswith("_c05") else CLIPN
    if name == "clip_b16":
        return _HFImageTower("openai/clip-vit-base-patch16", "clip"), 224, CLIPN
    if name == "siglip2_b":
        return _HFImageTower("google/siglip2-base-patch16-256", "siglip"), 256, HALF
    if name == "pe_core_b":
        import timm

        m = _Timm("vit_pe_core_base_patch16_224.fb")
        cfg = timm.data.resolve_model_data_config(m.m)
        return m, cfg["input_size"][-1], (np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32))
    raise ValueError(name)


def load_finetuned(name):
    ck = torch.load(os.path.join(ROOT, "weights", f"{name}.pt"), map_location="cpu", weights_only=True)
    module, size, norm = build_backbone(ck["base"])
    module.load_state_dict(ck["state_dict"])
    return module, size, norm


def build(name, dev="cuda"):
    """Return fn(list[PIL]) -> np.ndarray (B, D) of L2-normalized embeddings."""
    if name in ("clipreid_veri", "clipreid_veri_imnet", "siglip2_reid"):
        return _build_onnx(name)
    module, size, norm = load_finetuned(name) if name.startswith("ft_") else build_backbone(name)
    # DINOv3 ViT-L overflows in fp16 (all-NaN embeddings); bf16 matches fp32 (cos 0.9998), so DINOv3 runs in bf16
    dt = torch.bfloat16 if "dinov3" in name else torch.float16
    module = module.to(dev, dt).eval()

    @torch.inference_mode()
    def f(imgs):
        e = module(to_tensor(imgs, size, norm).to(dev, dt))
        return torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy()
    return f


def _build_onnx(name):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    ort.preload_dlls()
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if name.startswith("clipreid_veri"):
        sess = ort.InferenceSession(hf_hub_download("occurra/vehicle_vit_clip_reid", "vehicle_vit_clip_reid.onnx"), providers=prov)
        inp = sess.get_inputs()[0]
        size = inp.shape[2] if isinstance(inp.shape[2], int) else 256
        norm = IMNET if name.endswith("imnet") else CLIPN  # sibling model card: CLIP norm reproduces published VeRi numbers

        def f(imgs):
            e = sess.run(None, {inp.name: to_tensor(imgs, size, norm).numpy()})[0]
            return e / np.linalg.norm(e, axis=1, keepdims=True)
        return f
    from transformers import Siglip2ImageProcessor

    sess = ort.InferenceSession(hf_hub_download("occurra/vehicle_reid_siglip2_naflex_512d", "vehicle_reid_siglip2_naflex_512d.onnx"), providers=prov)
    proc = Siglip2ImageProcessor(max_num_patches=256, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=Image.BILINEAR)

    def f(imgs):
        b = proc(images=imgs, return_tensors="np")
        e = sess.run(None, {"pixel_values": b["pixel_values"].astype(np.float32),
                            "pixel_attention_mask": b["pixel_attention_mask"].astype(np.int64),
                            "spatial_shapes": b["spatial_shapes"].astype(np.int64)})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    return f
