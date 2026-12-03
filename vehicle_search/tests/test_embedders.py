"""Embedders (slow: downloads SigLIP2 weights and uses the GPU when available).

The finetuned loader is checked with a synthetic checkpoint: the state_dict of the base model in the checkpoint format,
loaded with strict key matching, must give the embeddings of the base model.
"""
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.slow
REPO, REV = "google/siglip2-base-patch16-384", "f775b65a79762255128c981547af89addcfe0f88"
torch = embedders = cache = None  # imported by the fixture below, so that collecting this module does not import torch


@pytest.fixture(scope="module", autouse=True)
def _imports():
    global torch, embedders, cache
    import torch
    from vehicle_search import cache, embedders


def images():
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((120, 200), (384, 384), (50, 90))]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    base = embedders.load_tower(REPO, REV)
    path = tmp_path_factory.mktemp("ck") / "synthetic.pt"
    torch.save(dict(base="siglip2_b_384", revision=REV, state_dict=base.state_dict(), epoch=0, val_mAP=0.0), path)
    return path, base


def test_finetuned_checkpoint_equals_base(checkpoint):
    path, base = checkpoint
    cfg, p = embedders.resolve({"name": "finetuned", "checkpoint": str(path), "fp16": False})
    assert (cfg["repo"], cfg["revision"], cfg["input_size"], cfg["epoch"]) == (REPO, REV, 384, 0)
    assert cfg["checkpoint"] == "synthetic.pt" and cfg["checkpoint_sha256"] == cache.sha256_file(path)
    ft = embedders.build(cfg, p)
    ref = embedders.Embedder(base, cfg)  # pretrained base weights, same preprocessing
    a, b = ft.embed(images()), ref.embed(images())
    assert a.shape == (3, 768) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    assert np.abs(a - b).max() < 1e-5


def test_finetuned_checkpoint_strict_keys_and_format(checkpoint, tmp_path):
    path, _ = checkpoint
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = dict(ck["state_dict"])
    sd.pop(next(k for k in sd if k.startswith("blocks.")))
    torch.save({**ck, "state_dict": sd}, tmp_path / "missing_key.pt")
    cfg, p = embedders.resolve({"name": "finetuned", "checkpoint": str(tmp_path / "missing_key.pt")})
    with pytest.raises(RuntimeError, match="Missing key"):
        embedders.build(cfg, p)
    torch.save({**ck, "base": "dinov3_b"}, tmp_path / "other_base.pt")
    with pytest.raises(ValueError, match="expected dict"):
        embedders.resolve({"name": "finetuned", "checkpoint": str(tmp_path / "other_base.pt")})


def test_load_for_index_checks_provenance(checkpoint, tmp_path):
    path, _ = checkpoint
    cfg, _ = embedders.resolve({"name": "finetuned", "checkpoint": str(path)})
    manifest = dict(config=dict(embedder=cfg), models=dict(embedder=embedders.provenance(cfg)), embedding_dim=768)
    assert embedders.load_for_index(manifest, checkpoint=str(path)).dim == 768
    ck = torch.load(path, map_location="cpu", weights_only=True)
    torch.save({**ck, "epoch": 1}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="differs from the one of the index"):
        embedders.load_for_index(manifest, checkpoint=str(tmp_path / "other.pt"))


def test_image_inputs():
    emb = embedders.build(*embedders.resolve({"name": "siglip2_b_256", "fp16": False}))
    imgs = images()
    a = emb.embed(imgs)
    assert emb.dim == 768 and a.shape == (3, 768)
    assert np.array_equal(a, emb.embed([Image.fromarray(x) for x in imgs]))  # PIL and RGB numpy arrays agree
    # converted to RGB; compared at the same batch size (GPU results differ slightly between batch sizes)
    assert np.array_equal(emb.embed(imgs[1:2]), emb.embed([Image.fromarray(imgs[1]).convert("RGBA")]))
    assert np.abs(emb.embed(imgs[1:2]) - a[1:2]).max() < 1e-4
    assert emb.embed([]).shape == (0, 768)
    with pytest.raises(ValueError, match="uint8 RGB"):
        emb.embed([imgs[0].astype(np.float32)])
