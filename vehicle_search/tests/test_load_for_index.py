"""load_for_index identifies a finetuned checkpoint by SHA-256, base and revision (not its file name) and takes a relative
checkpoint path relative to the working directory. CPU only: model building is replaced by a stub, but the module
imports torch."""
import shutil
import types

import pytest


def test_load_for_index_identity_and_path(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from vehicle_search import embedders

    ck = dict(base="siglip2_b_384", revision="f775b65a79762255128c981547af89addcfe0f88", state_dict={}, epoch=1, val_mAP=0.5)
    torch.save(ck, tmp_path / "original.pt")
    cfg, _ = embedders.resolve({"name": "finetuned", "checkpoint": str(tmp_path / "original.pt"), "device": "cpu"})
    manifest = dict(config=dict(embedder=cfg), models=dict(embedder=embedders.provenance(cfg)), embedding_dim=768)
    monkeypatch.setattr(embedders, "build", lambda cfg, path: types.SimpleNamespace(dim=768, path=path))
    shutil.copy(tmp_path / "original.pt", tmp_path / "renamed.pt")
    assert embedders.load_for_index(manifest, str(tmp_path / "renamed.pt"), "cpu").path == str(tmp_path / "renamed.pt")
    torch.save({**ck, "epoch": 2}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="differs from the one of the index"):
        embedders.load_for_index(manifest, str(tmp_path / "other.pt"), "cpu")
    monkeypatch.chdir(tmp_path)  # a relative path is taken relative to the working directory, not the project directory
    assert embedders.load_for_index(manifest, "renamed.pt", "cpu").path == str(tmp_path / "renamed.pt")
    with pytest.raises(ValueError, match="checkpoint is required"):
        embedders.load_for_index(manifest, None, "cpu")
