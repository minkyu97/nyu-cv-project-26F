"""Re-ID embedders: build(resolved settings) -> Embedder; Embedder.embed(images) -> (N, D) float32, L2-normalised.

Images are PIL images or H x W x 3 uint8 numpy arrays in RGB order. Gallery crops and query photos go through the same
preprocessing: RGB, bicubic resize to the square input size (PIL), scale to [0, 1], mean and standard deviation 0.5; the
embedding is the L2-normalised pooled output of the SigLIP2 image tower.

  siglip2_b_256  google/siglip2-base-patch16-256, generic image tower (no Re-ID training), input 256 x 256, 768-d
  finetuned      fine-tuned google/siglip2-base-patch16-384 image tower, input 384 x 384, loaded from a checkpoint file
                 (.pt) holding dict(base="siglip2_b_384", revision=<Hugging Face revision of the base>, state_dict=...,
                 epoch=..., val_mAP=...); the state_dict keys must match exactly (m.* = the SigLIP2 model, blocks.* = its
                 vision encoder layers)
"""
import os

import numpy as np
import torch
from PIL import Image

from . import cache, config

VERSION = 1  # part of the embeddings cache key: bump when the preprocessing, the model code or the crop decoding
# (build_index, stage 5) changes
EMBEDDERS = {
    "siglip2_b_256": dict(repo="google/siglip2-base-patch16-256", revision="3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
                          fp16=True, batch=64, device="auto"),
    "finetuned": dict(checkpoint="", fp16=True, batch=64, device="auto"),
}
FINETUNE_BASES = {"siglip2_b_384": "google/siglip2-base-patch16-384"}
INPUT_SIZE = {"google/siglip2-base-patch16-256": 256, "google/siglip2-base-patch16-384": 384}


def resolve(section):
    """-> (resolved settings, checkpoint path or None). The resolved settings identify the embeddings (cache key, manifest)."""
    import transformers

    cfg = config.component(section, EMBEDDERS)
    cfg["device"] = config.resolve_device(cfg["device"])
    cfg["fp16"] = bool(cfg["fp16"] and cfg["device"].startswith("cuda"))
    path = None
    if cfg["name"] == "finetuned":
        if not cfg["checkpoint"]:
            raise ValueError("embedder.checkpoint is required for the finetuned embedder")
        path = config.project_path(cfg["checkpoint"])
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if ck.get("base") not in FINETUNE_BASES or "revision" not in ck or "state_dict" not in ck:
            raise ValueError(f"{path}: expected dict(base in {list(FINETUNE_BASES)}, revision, state_dict, ...), got keys {sorted(ck)}")
        cfg.update(checkpoint=os.path.basename(path), checkpoint_sha256=cache.sha256_file(path), base=ck["base"],
                   repo=FINETUNE_BASES[ck["base"]], revision=ck["revision"], epoch=_plain(ck.get("epoch")), val_mAP=_plain(ck.get("val_mAP")))
    cfg.update(input_size=INPUT_SIZE[cfg["repo"]], transformers=transformers.__version__)
    return cfg, path


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def provenance(cfg):
    keys = ("name", "repo", "revision") + (("base", "checkpoint", "checkpoint_sha256", "epoch", "val_mAP") if cfg["name"] == "finetuned" else ())
    return {k: cfg[k] for k in keys}


class _ImageTower(torch.nn.Module):
    """SigLIP2 model whose image tower gives the embedding; module names match the fine-tuning checkpoints."""

    def __init__(self, model):
        super().__init__()
        self.m = model
        self.blocks = model.vision_model.encoder.layers  # alias, so checkpoint keys blocks.* load with strict matching

    def forward(self, x):
        e = self.m.get_image_features(pixel_values=x)
        return e.pooler_output if hasattr(e, "pooler_output") else e


def _to_pil(im):
    if isinstance(im, Image.Image):
        return im.convert("RGB")
    a = np.asarray(im)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError(f"expected H x W x 3 uint8 RGB arrays, got {a.dtype} {a.shape}")
    return Image.fromarray(a)


def to_tensor(images, size):
    # bicubic, not the bilinear of the model's preprocessor config: the fine-tuned checkpoint was trained and evaluated
    # with bicubic resizing (as was experiments/crop_selection), and its reference embeddings are matched only this way
    arr = np.stack([np.asarray(_to_pil(im).resize((size, size), Image.BICUBIC), np.float32) / 255.0 for im in images])
    return torch.from_numpy(((arr - 0.5) / 0.5).transpose(0, 3, 1, 2).copy())


class Embedder:
    """embed(images) -> (N, D) float32 L2-normalised embeddings; images: PIL images or H x W x 3 uint8 RGB arrays."""

    def __init__(self, module, cfg):
        self.config, self.size, self.batch = cfg, cfg["input_size"], cfg["batch"]
        self.device, self.dtype = cfg["device"], torch.float16 if cfg["fp16"] else torch.float32
        self.module = module.to(self.device, self.dtype).eval()
        self.dim = int(self.embed([np.zeros((self.size, self.size, 3), np.uint8)]).shape[1])

    @torch.inference_mode()
    def embed(self, images):
        out = []
        for i in range(0, len(images), self.batch):
            e = self.module(to_tensor(images[i:i + self.batch], self.size).to(self.device, self.dtype))
            out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)


def load_tower(repo, revision, state_dict=None):
    """SigLIP2 image tower: pretrained weights, or the architecture of repo@revision with state_dict loaded strictly."""
    from transformers import AutoConfig, AutoModel

    if state_dict is None:
        return _ImageTower(AutoModel.from_pretrained(repo, revision=revision))
    tower = _ImageTower(AutoModel.from_config(AutoConfig.from_pretrained(repo, revision=revision)))
    tower.load_state_dict(state_dict, strict=True)
    return tower


def build(cfg, path=None):
    """cfg: settings from resolve(); path: checkpoint path (finetuned)."""
    if cfg["name"] == "finetuned":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return Embedder(load_tower(cfg["repo"], cfg["revision"], ck["state_dict"]), cfg)
    return Embedder(load_tower(cfg["repo"], cfg["revision"]), cfg)


def identity(prov):
    """The provenance fields that identify the model: name, repo, revision and, for finetuned, base and checkpoint
    SHA-256 (not the file name)."""
    keys = ("name", "repo", "revision") + (("base", "checkpoint_sha256") if prov["name"] == "finetuned" else ())
    return {k: prov.get(k) for k in keys}


def load_for_index(manifest, checkpoint=None, device="auto"):
    """The embedder that produced an index (query photos must be embedded with it). checkpoint: path of the finetuned
    checkpoint, taken as given (absolute or relative to the working directory); its SHA-256 must equal the one in the
    manifest, its file name may differ."""
    sec = manifest["config"]["embedder"]
    keep = set(EMBEDDERS[sec["name"]]) - {"checkpoint", "device"}
    ck = {"checkpoint": os.path.abspath(checkpoint) if checkpoint else ""} if sec["name"] == "finetuned" else {}
    cfg, path = resolve({"name": sec["name"], "device": device, **{k: sec[k] for k in keep}, **ck})
    if identity(provenance(cfg)) != identity(manifest["models"]["embedder"]):
        raise ValueError(f"embedder {identity(provenance(cfg))} differs from the one of the index {identity(manifest['models']['embedder'])}")
    emb = build(cfg, path)
    if emb.dim != manifest["embedding_dim"]:
        raise ValueError(f"embedding dimension {emb.dim} differs from the index ({manifest['embedding_dim']})")
    return emb
