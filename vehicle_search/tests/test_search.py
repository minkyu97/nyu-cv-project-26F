"""Search API on a synthetic index with a fake embedder: ranking, top-k, filters, threshold semantics, the equality of
search and score, a search with precomputed scores, bad inputs, the command line, and sighting_frames on a small
synthetic MJPG video. CPU only; no torch."""
import json
import math
import os
from typing import ClassVar

import cv2
import numpy as np
import pytest
from PIL import Image

from vehicle_search import index as index_mod
from vehicle_search import search
from vehicle_search.index import FORMAT_VERSION, load_index, sighting_id, write_index

# (scenario, camera, track id, cosine to the query e0, first frame, number of frames); rows 2 and 3 tie exactly
SIGHTINGS = [("S04", "c016", 1, 0.2, 1, 5), ("S05", "c010", 1, 0.9, 3, 50), ("S05", "c010", 2, 0.5, 1, 2),
             ("S05", "c016", 1, 0.5, 1, 4), ("S05", "c016", 2, -0.3, 1, 3), ("S05", "c017", 1, 0.7, 1, 6)]
ORDER = [1, 5, 2, 3, 0, 4]  # rows by decreasing score, ties in row order
CAMERAS = [("S04", "c016"), ("S05", "c010"), ("S05", "c016"), ("S05", "c017")]
W, H, FPS, OFFSET = 64, 48, 10.0, 1.5
Q = np.array([1, 0, 0], np.float32)


def make_index(path, threshold=None):
    sightings, E, rows, off, thumbs = [], [], [], [0], {}
    for scen, cam, tid, c, f0, k in SIGHTINGS:
        sid = sighting_id(scen, cam, tid)
        E.append([c, math.sqrt(1 - c * c), 0])
        r = np.c_[np.arange(f0, f0 + k), np.tile([10, 12, 20, 15, 0.9], (k, 1))]
        sightings.append(dict(sighting_id=sid, scenario=scen, camera=cam, track_id=tid, first_frame=f0, last_frame=f0 + k - 1,
                              num_detections=k, start_time=OFFSET + (f0 - 1) / FPS, end_time=OFFSET + (f0 + k - 2) / FPS,
                              embedding_frames=[f0], thumbnail=f"thumbs/{sid}.jpg"))
        rows.append(r)
        off.append(off[-1] + k)
        thumbs[sid] = b"\xff\xd8 not a real jpeg"
    cams = [dict(scenario=s, camera=c, frame_count=60, frame_range=[1, 60], fps=FPS, time_offset=OFFSET, width=W, height=H,
                 tracks=1, tracklets=1, sightings=1) for s, c in CAMERAS]
    manifest = dict(format_version=FORMAT_VERSION, created_utc="2026-12-01T00:00:00Z", scenarios=["S04", "S05"], cameras=cams,
                    counts=dict(sightings=len(sightings), boxes=off[-1]), config=dict(embedder={"name": "siglip2_b_256"}),
                    models=dict(embedder={"name": "siglip2_b_256"}), embedding_dim=3,
                    matching=dict(method="cosine", params={}), threshold=threshold, code=dict(git_commit=None, git_dirty=None))
    return load_index(write_index(str(path), manifest, sightings, np.array(E, np.float32), np.concatenate(rows), np.array(off), thumbs))


@pytest.fixture
def idx(tmp_path):
    return make_index(tmp_path / "idx")


class FakeEmbedder:
    """Embedding of an image = VECTORS[value of its first pixel]; records what it was given."""
    VECTORS: ClassVar[dict] = {0: Q, 1: np.array([0, 1, 0], np.float32)}

    def __init__(self):
        self.seen = []

    def embed(self, images):
        self.seen += images
        return np.stack([self.VECTORS[int(np.asarray(im)[0, 0, 0])] for im in images])


@pytest.fixture
def searcher(idx, monkeypatch):
    calls = []
    monkeypatch.setattr(search, "_load_embedder", lambda m, ck, dev: calls.append((m, ck, dev)) or FakeEmbedder())
    s = search.Searcher(idx.path, checkpoint="ck.pt", device="cpu")
    s.calls = calls
    return s


def rows_of(res):
    return [h.row for h in res.hits]


# ---- score and ranking ----

def test_score_is_cosine_and_dispatched_on_the_manifest(idx, monkeypatch):
    S = search.score(np.stack([Q, 3 * Q, [0, 1, 0]]), idx)  # queries are L2-normalised
    assert S.shape == (3, 6) and S.dtype == np.float32
    assert np.allclose(S[0], [x[3] for x in SIGHTINGS], atol=1e-6) and np.array_equal(S[0], S[1])
    assert np.array_equal(search.score(Q, idx), S[:1])  # one query [D] -> [1, N]
    assert set(search.MATCHING) == set(index_mod.MATCHING_METHODS)  # every method the index accepts can be scored
    monkeypatch.setitem(search.MATCHING, "negated", lambda Q, index, sign: sign * search.cosine(Q, index))
    idx.manifest["matching"] = dict(method="negated", params=dict(sign=-1.0))
    assert np.array_equal(search.score(Q, idx), -S[:1])
    assert rows_of(search.search_embedding(idx, Q, top_k=None)) == [4, 0, 2, 3, 5, 1]  # search ranks with score()
    idx.manifest["matching"]["method"] = "l2"
    with pytest.raises(ValueError, match="unknown matching method 'l2'"):
        search.score(Q, idx)


def test_scores_do_not_depend_on_the_batch():
    """The scores of a query are bit-identical alone and in a batch of any size or memory layout, so that experiments
    that score many queries at once measure exactly what the search of one photo does."""
    rng = np.random.default_rng(0)
    E = rng.normal(size=(300, 96)).astype(np.float32)
    idx = index_mod.Index("", dict(matching=dict(method="cosine", params={})), [], E / np.linalg.norm(E, axis=1, keepdims=True),
                          np.zeros((0, 6), np.float32), np.zeros(1, np.int64))
    Q = (rng.normal(size=(70, 96)) * rng.uniform(0.1, 3, (70, 1))).astype(np.float32)
    for batch in (Q, np.asfortranarray(Q), Q[::2], Q[:2].astype(np.float64)):
        S = search.score(batch, idx)
        assert all(np.array_equal(S[i], search.score(batch[i], idx)[0]) for i in range(len(batch)))
    ref = (Q / np.linalg.norm(Q, axis=1, keepdims=True)).astype(np.float64) @ idx.embeddings.T.astype(np.float64)
    assert np.abs(search.score(Q, idx) - ref).max() < 1e-6


def test_ranking_order_records_and_top_k(idx):
    res = search.search_embedding(idx, Q, top_k=None)
    assert rows_of(res) == ORDER and [h.rank for h in res.hits] == [1, 2, 3, 4, 5, 6]
    assert res.found and res.threshold is None and res.searched == 6 and res.matches == 6
    S = search.score(Q, idx)[0]
    assert [h.score for h in res.hits] == [float(S[r]) for r in ORDER]  # exactly the scores of score()
    h = res.hits[0]
    s = idx.sightings[1]
    assert (h.sighting_id, h.scenario, h.camera, h.track_id, h.first_frame, h.last_frame, h.num_detections) == \
           (s["sighting_id"], "S05", "c010", 1, 3, 52, 50)
    assert (h.start_time, h.end_time) == (s["start_time"], s["end_time"])
    assert h.thumbnail == os.path.abspath(idx.thumbnail(1)) and os.path.isfile(h.thumbnail)
    assert rows_of(search.search_embedding(idx, Q)) == ORDER  # default top_k 10 > N
    assert rows_of(search.search_embedding(idx, Q, top_k=3)) == ORDER[:3]
    assert np.array_equal(res.query, Q) and res.query.dtype == np.float32
    json.dumps(res.to_dict())  # JSON-serialisable


def test_filters(idx):
    def rows(**kw):
        return rows_of(search.search_embedding(idx, Q, top_k=None, **kw))
    assert rows(scenario="S04") == [0]
    assert rows(cameras=["c016"]) == [3, 0, 4]  # a camera name selects it in every scenario
    assert rows(cameras="c016", scenario="S05") == [3, 4]
    assert rows(exclude_cameras=["c010"]) == [5, 3, 0, 4]
    assert rows(cameras=["c010", "c016"], exclude_cameras=["c016"]) == [1, 2]
    res = search.search_embedding(idx, Q, cameras=[])  # an empty list keeps no camera
    assert (res.found, res.hits, res.searched) == (False, [], 0)
    with pytest.raises(ValueError, match="camera c999 is not in the index"):
        search.search_embedding(idx, Q, exclude_cameras=["c999"])
    with pytest.raises(ValueError, match=r"camera c017 is not in the index \(S04\)"):
        search.search_embedding(idx, Q, scenario="S04", cameras=["c017"])
    with pytest.raises(ValueError, match="scenario 'S01' is not in the index"):
        search.search_embedding(idx, Q, scenario="S01")
    for bad in ([10], 10, {"c010": 1}):
        with pytest.raises(ValueError, match="must be camera names"):
            search.search_embedding(idx, Q, cameras=bad)


# ---- threshold ----

def test_threshold_semantics(tmp_path):
    idx = make_index(tmp_path / "null")
    res = search.search_embedding(idx, Q)  # manifest null: no cut
    assert res.found and res.threshold is None and len(res.hits) == 6
    res = search.search_embedding(idx, Q, threshold=0.6)  # explicit number over a null manifest
    assert rows_of(res) == [1, 5] and res.threshold == 0.6 and res.matches == 2 and res.searched == 6

    idx = make_index(tmp_path / "set", threshold=0.6)
    res = search.search_embedding(idx, Q)  # manifest number
    assert rows_of(res) == [1, 5] and res.threshold == 0.6 and res.found
    res = search.search_embedding(idx, Q, top_k=1)
    assert rows_of(res) == [1] and res.matches == 2
    res = search.search_embedding(idx, Q, threshold=0.95)  # override, nothing reaches it: "Not found"
    assert (res.found, res.hits, res.threshold, res.matches, res.searched) == (False, [], 0.95, 0, 6)
    res = search.search_embedding(idx, Q, threshold=None, top_k=None)  # explicit None: no cut
    assert rows_of(res) == ORDER and res.threshold is None
    at = search.score(Q, idx)[0][2]  # a score equal to the threshold is kept (both tied rows)
    assert rows_of(search.search_embedding(idx, Q, threshold=float(at))) == [1, 5, 2, 3]
    res = search.search_embedding(idx, Q, threshold=0.6, cameras=["c016"])  # filters and threshold together
    assert not res.found and res.searched == 3 and res.matches == 0
    for bad in ("high", float("nan"), float("inf"), True, [0.5]):
        with pytest.raises(ValueError, match="threshold must be"):
            search.search_embedding(idx, Q, threshold=bad)


# ---- photo search through the Searcher ----

def test_searcher_loads_the_index_and_its_embedder(searcher, idx):
    (manifest, ck, dev), = searcher.calls
    assert manifest == idx.manifest and (ck, dev) == ("ck.pt", "cpu") and searcher.threshold is None


def test_search_equals_search_embedding_of_the_photo_embedding(searcher):
    photo = np.zeros((40, 70, 3), np.uint8)
    res = searcher.search(photo, top_k=4, exclude_cameras=["c017"])
    assert searcher.embedder.seen[-1] is photo
    ref = searcher.search_embedding(Q, top_k=4, exclude_cameras=["c017"])
    assert [(h.row, h.score) for h in res.hits] == [(h.row, h.score) for h in ref.hits] == \
           [(r, float(search.score(Q, searcher.index)[0][r])) for r in (1, 2, 3, 0)]
    pil = Image.fromarray(np.ones((9, 5, 3), np.uint8))
    assert rows_of(searcher.search(pil, top_k=1)) == [0]  # query e1: row 0 has the largest e1 component


def test_exif_orientation_is_applied(searcher):
    im = Image.new("RGB", (4, 2))
    im.getexif()[0x0112] = 6  # rotated 90 degrees: displayed as 2 x 4
    searcher.search(im)
    assert searcher.embedder.seen[-1].size == (2, 4)


@pytest.mark.parametrize("bad", [np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), np.float32),
                                 np.zeros((0, 8, 3), np.uint8), [[0, 0, 0]], None, "photo.jpg"])
def test_bad_images_are_rejected(searcher, bad):
    with pytest.raises(ValueError, match="image must be a PIL image or an H x W x 3 uint8 RGB array"):
        searcher.search(bad)


@pytest.mark.parametrize("kw, msg", [
    (dict(vector=np.zeros(3, np.float32)), "query embedding is zero"),
    (dict(vector=np.array([1, 0, np.nan], np.float32)), "non-finite"),
    (dict(vector=np.ones(4, np.float32)), r"shape \[q, 3\] or \[3\]"),
    (dict(vector=np.ones((1, 3), np.float32)), r"one embedding of shape \[D\]"),
    (dict(vector=np.array(["a", "b", "c"])), "must be numeric"),
    (dict(top_k=0), "top_k must be a positive integer"),
    (dict(top_k=-1), "top_k must be a positive integer"),
    (dict(top_k=2.5), "top_k must be a positive integer"),
    (dict(top_k=True), "top_k must be a positive integer"),
])
def test_bad_search_arguments(idx, kw, msg):
    with pytest.raises(ValueError, match=msg):
        search.search_embedding(idx, **{"vector": Q, **kw})


def test_search_with_precomputed_scores_equals_the_search_without(idx, monkeypatch):
    for v in (Q, np.array([0.3, 0.9, 0.1], np.float32)):
        sc = search.score(v, idx)
        for kw in ({}, dict(top_k=None, threshold=None), dict(top_k=2, threshold=0.5), dict(threshold=0.95),
                   dict(scenario="S05", cameras=["c016"]), dict(exclude_cameras="c010", top_k=None, threshold=0.0)):
            ref = search.search_embedding(idx, v, **kw)
            for s in (sc, sc[0]):  # [1, N] as returned by score(), or [N]
                res = search.search_embedding(idx, v, scores=s, **kw)
                assert res.to_dict() == ref.to_dict() and np.array_equal(res.query, ref.query) and res.query.dtype == np.float32
    monkeypatch.setattr(search, "score", lambda *a: pytest.fail("scored again"))
    other = np.arange(len(idx), dtype=np.float32)  # the given scores are used as they are
    res = search.search_embedding(idx, Q, top_k=None, threshold=None, scores=other)
    assert [h.row for h in res.hits] == list(range(len(idx)))[::-1] and [h.score for h in res.hits] == [5.0, 4, 3, 2, 1, 0]


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((2, 6)), np.ones((6, 1)), np.r_[np.ones(5), np.nan],
                                 np.array(["a"] * 6), np.ones(6, bool)])
def test_bad_precomputed_scores(idx, bad):
    with pytest.raises(ValueError, match="scores must be 6 finite numbers"):
        search.search_embedding(idx, Q, scores=bad)


def test_precomputed_scores_still_check_the_vector_and_are_keyword_only(idx):
    sc = search.score(Q, idx)
    with pytest.raises(ValueError, match=r"shape \[q, 3\] or \[3\]"):
        search.search_embedding(idx, np.ones(4, np.float32), scores=sc)
    with pytest.raises(ValueError, match="non-finite"):
        search.search_embedding(idx, np.array([1, 0, np.nan], np.float32), scores=sc)
    with pytest.raises(TypeError):
        search.search_embedding(idx, Q, 10, None, None, None, None, sc)


def test_command_line(searcher, idx, tmp_path, monkeypatch, capsys):
    Image.fromarray(np.zeros((6, 6, 3), np.uint8)).save(tmp_path / "q.png")
    search.main(["--index", idx.path, "--image", str(tmp_path / "q.png"), "--top-k", "2", "--threshold", "none", "--exclude-cameras", "c017"])
    out = json.loads(capsys.readouterr().out)
    assert out["found"] and out["threshold"] is None and [h["row"] for h in out["hits"]] == [1, 2] and out["searched"] == 5
    search.main(["--index", idx.path, "--image", str(tmp_path / "q.png"), "--top-k", "all", "--threshold", "0.95"])
    out = json.loads(capsys.readouterr().out)
    assert (out["found"], out["hits"], out["threshold"]) == (False, [], 0.95)
    for bad in (["--top-k", "0"], ["--top-k", "x"], ["--threshold", "nan"], ["--threshold", "high"]):
        with pytest.raises(SystemExit):
            search.main(["--index", idx.path, "--image", str(tmp_path / "q.png"), *bad])


# ---- supporting frames ----

@pytest.fixture
def root(tmp_path):
    """Dataset root with a 60-frame video for S05 c010; frame f is uniformly grey at 4 f."""
    cam = tmp_path / "data" / "validation" / "S05" / "c010"
    cam.mkdir(parents=True)
    w = cv2.VideoWriter(str(cam / "vdo.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for f in range(1, 61):
        w.write(np.full((H, W, 3), 4 * f, np.uint8))
    w.release()
    return str(tmp_path / "data")


def test_sighting_frames(idx, root):
    frames = search.sighting_frames(idx, 1, n=3, dataset_root=root)  # frames 3 .. 52: the gap to frame 27 is seeked over
    assert [f.frame for f in frames] == [3, 27, 52]
    for f in frames:
        assert f.image.shape == (H, W, 3) and f.image.dtype == np.uint8 and f.box == (10.0, 12.0, 20.0, 15.0)
        assert f.time == round(OFFSET + (f.frame - 1) / FPS, 3) and type(f.time) is float and type(f.frame) is int
        assert abs(int(f.image[40, 50, 1]) - 4 * f.frame) <= 3  # the right frame (grey level), outside the box
        r, g, b = (int(v) for v in f.image[12, 20])  # top edge of the box: drawn in red
        assert r > 150 and g < 100 and b < 100
    assert [f.frame for f in search.sighting_frames(idx, 2, n=5, dataset_root=root)] == [1, 2]  # fewer frames than n
    assert [f.frame for f in search.sighting_frames(idx, 1, n=1, dataset_root=root)] == [3]
    plain = search.sighting_frames(idx, 1, n=3, dataset_root=root, box_color=None)  # without the box
    green = search.sighting_frames(idx, 1, n=3, dataset_root=root, box_color=(0, 255, 0))
    for f, p, g in zip(frames, plain, green, strict=True):
        assert p.frame == f.frame and p.box == f.box
        assert abs(int(p.image[12, 20, 1]) - 4 * f.frame) <= 3  # the frame's grey level where the box would be
        assert np.array_equal(p.image[40:, 40:], f.image[40:, 40:])  # identical away from the box
        r, gg, bb = (int(v) for v in g.image[12, 20])
        assert gg > 150 and r < 100 and bb < 100


def test_sighting_frames_given_frames(idx, root):
    frames = search.sighting_frames(idx, 1, dataset_root=root, frames=[40, 3, 27, 27])  # sighting 1 has frames 3 .. 52
    assert [f.frame for f in frames] == [3, 27, 40]  # time order, each once
    for f in frames:
        assert f.box == (10.0, 12.0, 20.0, 15.0) and f.time == round(OFFSET + (f.frame - 1) / FPS, 3)
        assert abs(int(f.image[40, 50, 1]) - 4 * f.frame) <= 3  # the requested frame, decoded
    ref = search.sighting_frames(idx, 1, n=3, dataset_root=root)
    same = search.sighting_frames(idx, 1, dataset_root=root, frames=np.array([f.frame for f in ref]))
    assert all(np.array_equal(a.image, b.image) for a, b in zip(ref, same, strict=True))
    first = idx.sightings[1]["first_frame"]
    assert [f.frame for f in search.sighting_frames(idx, 1, dataset_root=root, frames=[first])] == [first]
    for bad in ([2], [3, 53], [], [3.0], [True], 3, "3"):
        with pytest.raises(ValueError, match="frames must be"):
            search.sighting_frames(idx, 1, dataset_root=root, frames=bad)


def test_sighting_frames_errors(idx, root):
    with pytest.raises(FileNotFoundError, match="video of S05 c016 not found"):
        search.sighting_frames(idx, 3, dataset_root=root)
    for row in (-1, 6, 1.0, True):
        with pytest.raises(ValueError, match="row must be an integer"):
            search.sighting_frames(idx, row, dataset_root=root)
    with pytest.raises(ValueError, match="n must be a positive integer"):
        search.sighting_frames(idx, 1, n=0, dataset_root=root)
    idx.manifest["cameras"][1]["width"] = 1920
    with pytest.raises(ValueError, match="wrong dataset_root"):
        search.sighting_frames(idx, 1, dataset_root=root)


# ---- cross-camera DBA (xcam_dba) ----

def ref_masked_dba(gallery, cameras, k, alpha):
    """Cross-camera DBA of experiments/matching_postprocessing (evaluate.masked_dba), for one scenario."""
    similarity = gallery @ gallery.T
    similarity[cameras[:, None] == cameras[None]] = -np.inf
    top = np.argsort(-similarity, axis=1)[:, :k]
    top = np.c_[np.arange(len(gallery)), top]
    weights = np.clip(np.take_along_axis(gallery @ gallery.T, top, axis=1), 0, None) ** alpha
    out = (gallery[top] * weights[..., None]).sum(1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def dba_index(n=120, d=24, scenarios=("S05",), seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, d))
    E = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
    sightings = [dict(scenario=scenarios[i % len(scenarios)], camera=f"c{i % 5:03d}") for i in range(n)]
    return index_mod.Index("", dict(matching=dict(method="xcam_dba", params=dict(k=3, alpha=3))), sightings, E,
                           np.zeros((0, 6), np.float32), np.zeros(n + 1, np.int64))


def test_xcam_dba_gallery_agrees_with_matching_postprocessing():
    idx = dba_index()
    cams = np.array([s["camera"] for s in idx.sightings])
    for k, alpha in ((2, 1), (3, 3), (5, 3)):
        G = search.xcam_dba_gallery(idx.embeddings, ["S05"] * len(cams), cams, k, alpha)
        assert np.allclose(G, ref_masked_dba(idx.embeddings.astype(np.float64), cams, k, alpha), atol=1e-12)


def test_xcam_dba_neighbours_stay_in_the_scenario_and_other_cameras():
    E = np.eye(4, dtype=np.float32)[[0, 0, 1, 1, 2]] + 0.01
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    # rows 0 and 1 are near-copies in two cameras of S05; rows 2, 3 near-copies in one camera of S04; row 4 alone in S06
    G = search.xcam_dba_gallery(E, ["S05", "S05", "S04", "S04", "S06"], ["c1", "c2", "c1", "c1", "c1"], 3, 1)
    assert np.allclose(G[0], G[1])  # each took the other as its only cross-camera neighbour
    S = E.astype(np.float64)
    assert np.allclose(G[0], (S[0] * (S[0] @ S[0]) + S[1] * (S[0] @ S[1])) / np.linalg.norm(S[0] * (S[0] @ S[0]) + S[1] * (S[0] @ S[1])))
    for i in (2, 3, 4):  # no other camera in the scenario: the sighting stays as it is
        assert np.allclose(G[i], S[i])


def dense_xcam_dba(E, scenarios, cameras, k, alpha):
    """The first implementation: one N x N similarity matrix over the whole index (reference for the per-scenario blocks)."""
    E, scenarios, cameras = E.astype(np.float64), np.asarray(scenarios), np.asarray(cameras)
    S = E @ E.T
    ok = (scenarios[:, None] == scenarios[None, :]) & (cameras[:, None] != cameras[None, :])
    nb = np.argsort(-np.where(ok, S, -np.inf), axis=1, kind="stable")[:, :k]
    top = np.c_[np.arange(len(E)), nb]
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    w[:, 1:] *= np.take_along_axis(ok, nb, 1)
    out = (E[top] * w[..., None]).sum(1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_xcam_dba_per_scenario_equals_the_whole_index_computation():
    for scenarios in (("S05",), ("S02", "S05", "S04"), ("S05", "S01")):
        idx = dba_index(n=90, scenarios=scenarios, seed=len(scenarios))
        sc, cm = [s["scenario"] for s in idx.sightings], [s["camera"] for s in idx.sightings]
        for k, alpha in ((2, 1), (3, 3), (30, 3)):  # k = 30: more than the candidates of a scenario with 3 x 6 sightings per camera
            assert np.allclose(search.xcam_dba_gallery(idx.embeddings, sc, cm, k, alpha), dense_xcam_dba(idx.embeddings, sc, cm, k, alpha), atol=1e-12)


def test_xcam_dba_needs_a_positive_alpha():
    """max(cosine, 0) ** 0 would be 1 for a neighbour of negative cosine (NumPy: 0 ** 0 == 1)."""
    idx = dba_index(n=20)
    sc, cm = [s["scenario"] for s in idx.sightings], [s["camera"] for s in idx.sightings]
    for alpha in (0, -1):
        with pytest.raises(ValueError, match="alpha must be > 0"):
            search.xcam_dba_gallery(idx.embeddings, sc, cm, 3, alpha)
    assert np.isfinite(search.xcam_dba_gallery(idx.embeddings, sc, cm, 3, 0.5)).all()


def test_xcam_dba_scores_cached_and_independent_of_the_batch():
    idx = dba_index()
    rng = np.random.default_rng(1)
    Qs = (rng.normal(size=(40, 24)) * rng.uniform(0.1, 3, (40, 1))).astype(np.float32)
    S = search.score(Qs, idx)
    assert S.dtype == np.float32 and S.shape == (40, 120)
    assert list(idx.derived) == [("xcam_dba", 3, 3)]
    G = idx.derived[("xcam_dba", 3, 3)]
    assert all(np.array_equal(S[i], search.score(Qs[i], idx)[0]) for i in range(len(Qs)))
    assert idx.derived[("xcam_dba", 3, 3)] is G  # computed once per loaded index
    ref = (Qs / np.linalg.norm(Qs, axis=1, keepdims=True)).astype(np.float64) @ G.T
    assert np.abs(S - ref).max() < 1e-6


def test_xcam_dba_index_loads_and_searcher_prepares_it(tmp_path, monkeypatch):
    idx = make_index(tmp_path / "idx")
    m = json.load(open(tmp_path / "idx" / "manifest.json"))
    m["matching"] = dict(method="xcam_dba", params=dict(k=3, alpha=3))
    json.dump(m, open(tmp_path / "idx" / "manifest.json", "w"))
    monkeypatch.setattr(search, "_load_embedder", lambda m, ck, dev: FakeEmbedder())
    s = search.Searcher(str(tmp_path / "idx"), checkpoint="ck.pt", device="cpu")
    assert s.index.manifest["matching"]["method"] == "xcam_dba" and list(s.index.derived) == [("xcam_dba", 3, 3)]
    res = s.search_embedding(Q, top_k=None, threshold=None)
    assert len(res.hits) == len(idx) and [h.score for h in res.hits] == sorted((h.score for h in res.hits), reverse=True)
