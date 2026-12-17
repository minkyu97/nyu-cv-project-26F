"""Index write -> load round trip and the validation of load_index."""
import json
import os

import numpy as np
import pytest

from vehicle_search.index import FORMAT_VERSION, IndexFormatError, check_output, load_index, sighting_id, write_index


def make(n=3, d=4, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, d)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    sightings, rows, off, thumbs = [], [], [0], {}
    for i in range(n):
        sid = sighting_id("S05", "c010", i + 1)
        k = i + 2
        r = np.c_[np.arange(10, 10 + k), np.full((k, 4), 5.0), np.full(k, 0.9)]
        sightings.append(dict(sighting_id=sid, scenario="S05", camera="c010", track_id=i + 1, first_frame=10, last_frame=9 + k,
                              num_detections=k, start_time=0.9, end_time=0.9 + (k - 1) / 10, embedding_frames=[10], thumbnail=f"thumbs/{sid}.jpg"))
        rows.append(r)
        off.append(off[-1] + k)
        thumbs[sid] = b"\xff\xd8 not a real jpeg"
    manifest = dict(format_version=FORMAT_VERSION, created_utc="2026-12-01T00:00:00Z", scenarios=["S05"], cameras=[],
                    counts=dict(sightings=n, boxes=off[-1]), config=dict(embedder={"name": "siglip2_b_256"}),
                    models=dict(embedder={"name": "siglip2_b_256"}), embedding_dim=d,
                    matching=dict(method="cosine", params={}), threshold=None, code=dict(git_commit=None, git_dirty=None))
    return manifest, sightings, E, np.concatenate(rows), np.array(off), thumbs


def test_round_trip(tmp_path):
    m, s, E, rows, off, thumbs = make()
    labels = {x["sighting_id"]: g for x, g in zip(s, (7, -1, 3))}
    out = write_index(str(tmp_path / "idx"), m, s, E, rows, off, thumbs, gt_labels=dict(rule="r", labels=labels))
    idx = load_index(out)
    assert len(idx) == 3 and idx.sightings == s and idx.manifest == m
    assert idx.embeddings.dtype == np.float32 and np.allclose(idx.embeddings, E)
    assert np.allclose(idx.boxes(1), rows[2:5]) and idx.boxes(1).shape == (3, 6)
    assert open(idx.thumbnail(2), "rb").read() == thumbs[s[2]["sighting_id"]]
    assert json.load(open(tmp_path / "idx" / "gt_labels.json"))["labels"] == labels
    assert sorted(os.listdir(tmp_path)) == ["idx"]  # no temporary directory left


def test_overwrite_replaces_previous_index(tmp_path):
    m, s, E, rows, off, thumbs = make(3)
    write_index(str(tmp_path / "idx"), m, s, E, rows, off, thumbs)
    m2, s2, E2, rows2, off2, thumbs2 = make(2, seed=1)
    write_index(str(tmp_path / "idx"), m2, s2, E2, rows2, off2, thumbs2)
    assert len(load_index(str(tmp_path / "idx"))) == 2
    assert len(os.listdir(tmp_path / "idx" / "thumbs")) == 2 and sorted(os.listdir(tmp_path)) == ["idx"]


def corrupt(tmp_path, fn):
    m, s, E, rows, off, thumbs = make()
    out = write_index(str(tmp_path / "idx"), m, s, E, rows, off, thumbs)
    fn(out, m, s, E, rows, off)
    return out


def corrupt_deflate(path, rows, offsets):
    """boxes.npz whose first compressed member has an invalid deflate stream (zlib.error when read)."""
    np.savez_compressed(path, rows=rows, offsets=offsets)
    b = bytearray(open(path, "rb").read())
    start = 30 + int.from_bytes(b[26:28], "little") + int.from_bytes(b[28:30], "little")
    b[start:start + 4] = b"\xff\xff\xff\xff"
    open(path, "wb").write(b)


def unsupported_compression(path, rows, offsets):
    """boxes.npz whose members claim an unsupported compression method (NotImplementedError when read)."""
    np.savez(path, rows=rows, offsets=offsets)
    b = bytearray(open(path, "rb").read())
    for sig, pos in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
        i = b.find(sig)
        while i >= 0:
            b[i + pos:i + pos + 2] = (99).to_bytes(2, "little")
            i = b.find(sig, i + 4)
    open(path, "wb").write(b)


def rewrite_json(out, name, obj):
    with open(os.path.join(out, name), "w") as f:
        json.dump(obj, f)


@pytest.mark.parametrize("fn, msg", [
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "format_version": 2}), "format_version 2 is not supported"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {k: v for k, v in m.items() if k != "threshold"}), "lacks threshold"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "threshold": "high"}), "threshold must be null or a finite number"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "l2", "params": {}}}), "unknown matching method"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "cosine", "params": {"k": 5}}}),
     "matching params of cosine must be empty"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 3}}}),
     "matching params of xcam_dba must be ['alpha', 'k'], got ['k']"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 0, "alpha": 3}}}),
     "k of xcam_dba must be an integer >= 1"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 2.5, "alpha": 3}}}),
     "k of xcam_dba must be an integer >= 1"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 3, "alpha": -1}}}),
     "alpha of xcam_dba must be a finite number > 0"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 3, "alpha": 0}}}),
     "alpha of xcam_dba must be a finite number > 0"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 3, "alpha": True}}}),
     "alpha of xcam_dba must be a finite number > 0"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", s[:2]), "manifest counts 3 sightings, sightings.json holds 2"),
    (lambda o, m, s, E, r, off: np.save(os.path.join(o, "embeddings.npy"), E[:2]), "embeddings.npy has 2 rows"),
    (lambda o, m, s, E, r, off: np.save(os.path.join(o, "embeddings.npy"), E[:, :3]), "dimension 3, manifest says 4"),
    (lambda o, m, s, E, r, off: np.save(os.path.join(o, "embeddings.npy"), E * 2), "not L2-normalised"),
    (lambda o, m, s, E, r, off: np.save(os.path.join(o, "embeddings.npy"), E.astype(np.float16)), "must be a float32 matrix"),
    (lambda o, m, s, E, r, off: np.savez(os.path.join(o, "boxes.npz"), rows=r, offsets=off[:-1]), "offsets must be"),
    (lambda o, m, s, E, r, off: np.savez(os.path.join(o, "boxes.npz"), rows=r[:, :5], offsets=off), "shape [M, 6]"),
    (lambda o, m, s, E, r, off: os.remove(os.path.join(o, s[1]["thumbnail"])), "thumbnail thumbs/S05_c010_000002.jpg is missing"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [s[0], s[0], s[2]]), "duplicate sighting id"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "num_detections": 9}] + s[1:]), "has 9 detections but 2 box rows"),
    (lambda o, m, s, E, r, off: os.remove(os.path.join(o, "boxes.npz")), "boxes.npz is missing"),
    # malformed files and wrong types (all must raise IndexFormatError, not a parser or attribute error)
    (lambda o, m, s, E, r, off: open(os.path.join(o, "manifest.json"), "w").write("{not json"), "manifest.json cannot be parsed"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", [m]), "must hold a JSON object"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", {"a": 1}), "sightings.json must hold a JSON list"),
    (lambda o, m, s, E, r, off: open(os.path.join(o, "embeddings.npy"), "wb").write(b"garbage"), "cannot be read"),
    (lambda o, m, s, E, r, off: open(os.path.join(o, "boxes.npz"), "wb").write(b"PK\x03\x04garbage"), "cannot be read"),
    (lambda o, m, s, E, r, off: np.save(open(os.path.join(o, "boxes.npz"), "wb"), r), "must be an .npz archive"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "threshold": True}), "threshold must be null or a finite number"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "format_version": True}), "format_version True is not supported"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": "cosine"}), "matching must be an object"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "counts": [3]}), "counts must be an object"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "embedding_dim": "4"}), "embedding_dim must be an integer"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [list(s[0].values())] + s[1:]), "sighting 0 must be a JSON object"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "track_id": "1"}] + s[1:]), "wrong type: track_id"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "embedding_frames": ["10"]}] + s[1:]), "wrong type: embedding_frames"),
    # corrupt archives: any parser error becomes IndexFormatError
    (lambda o, m, s, E, r, off: corrupt_deflate(os.path.join(o, "boxes.npz"), r, off), "cannot be read: error"),
    (lambda o, m, s, E, r, off: unsupported_compression(os.path.join(o, "boxes.npz"), r, off), "cannot be read: NotImplementedError"),
    # unsigned, decreasing offsets must not wrap around in np.diff
    (lambda o, m, s, E, r, off: np.savez(os.path.join(o, "boxes.npz"), rows=r, offsets=np.array([0, 5, 2, 9], np.uint64)), "offsets must be"),
    # manifest objects that the demo reads later
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "config": None}), "config must be an object holding an embedder"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "models": 3}), "models must be an object holding an embedder"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "models": {}}), "models must be an object holding an embedder"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "scenarios": "S05"}), "scenarios must be a list"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "cameras": {}}), "cameras must be a list"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "threshold": float("nan")}), "threshold must be null or a finite number"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "threshold": float("inf")}), "threshold must be null or a finite number"),
    # thumbnails must stay inside the index directory
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "thumbnail": "/etc/hostname"}] + s[1:]), "expected 'thumbs/S05_c010_000001.jpg'"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "thumbnail": "thumbs/../manifest.json"}] + s[1:]), "has thumbnail"),
    (lambda o, m, s, E, r, off: rewrite_json(o, "sightings.json", [{**s[0], "sighting_id": "../x", "thumbnail": "thumbs/../x.jpg"}] + s[1:]), "invalid id"),
])
def test_validation_errors(tmp_path, fn, msg):
    out = corrupt(tmp_path, fn)
    with pytest.raises(IndexFormatError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        load_index(out)


def test_xcam_dba_matching_is_accepted(tmp_path):
    out = corrupt(tmp_path, lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "matching": {"method": "xcam_dba", "params": {"k": 3, "alpha": 3}}}))
    assert load_index(out).manifest["matching"] == {"method": "xcam_dba", "params": {"k": 3, "alpha": 3}}


def test_threshold_number_is_accepted(tmp_path):
    out = corrupt(tmp_path, lambda o, m, s, E, r, off: rewrite_json(o, "manifest.json", {**m, "threshold": 0.42}))
    assert load_index(out).manifest["threshold"] == 0.42


def test_write_index_refuses_to_replace_other_directories(tmp_path):
    m, s, E, rows, off, thumbs = make()
    other = tmp_path / "cache"
    (other / "detections").mkdir(parents=True)
    (other / "detections" / "keep.npz").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="neither an index nor an empty directory"):
        write_index(str(other), m, s, E, rows, off, thumbs)
    assert (other / "detections" / "keep.npz").read_bytes() == b"x"  # untouched
    (tmp_path / "file").write_text("x")
    with pytest.raises(FileExistsError):
        write_index(str(tmp_path / "file"), m, s, E, rows, off, thumbs)
    (tmp_path / "empty").mkdir()
    assert len(load_index(write_index(str(tmp_path / "empty"), m, s, E, rows, off, thumbs))) == 3  # empty directory: replaced
    assert check_output(str(tmp_path / "empty")) is None  # an index: may be replaced


@pytest.mark.parametrize("content, msg", [
    ("{broken", "gt_labels.json cannot be parsed"),
    ('{"rule": "r"}', "must hold an object with a labels object"),
    ('{"labels": [1, 2, 3]}', "must hold an object with a labels object"),
    ('{"labels": {"S05_c010_000001": 1, "S05_c010_000002": 2}}', r"cover exactly the sighting ids \(0 unknown, 1 missing\)"),
    ('{"labels": {"S05_c010_000001": 1, "S05_c010_000002": 2, "S05_c010_000003": 3, "S05_c010_000009": 4}}', r"\(1 unknown, 0 missing\)"),
    ('{"labels": {"S05_c010_000001": true, "S05_c010_000002": 2, "S05_c010_000003": 3}}', "must be integers"),
    ('{"labels": {"S05_c010_000001": "1", "S05_c010_000002": 2, "S05_c010_000003": 3}}', "must be integers"),
])
def test_gt_labels_validation(tmp_path, content, msg):
    m, s, E, rows, off, thumbs = make()
    out = write_index(str(tmp_path / "idx"), m, s, E, rows, off, thumbs)
    assert len(load_index(out)) == 3  # without gt_labels.json
    (tmp_path / "idx" / "gt_labels.json").write_text(content)
    with pytest.raises(IndexFormatError, match=msg):
        load_index(out)
