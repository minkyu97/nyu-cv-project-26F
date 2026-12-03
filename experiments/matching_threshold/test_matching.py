"""Tests of matching.py on synthetic embeddings: the cosine path of vehicle_search, the reductions to cosine, agreement
with the implementations of experiments/matching_postprocessing (copied below as references), and the single-query
k-reciprocal form against the batch form where the two must agree.

  uv run --with pytest pytest -q test_matching.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import matching
from vehicle_search import search


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    centres = unit(rng.normal(size=(8, 16)))
    G = unit(np.repeat(centres, 5, 0) + 0.3 * rng.normal(size=(40, 16)))  # 8 vehicles x 5 sightings
    cams = np.tile(np.array(["c1", "c2", "c3", "c4", "c5"]), 8)
    q = unit(centres[3] + 0.3 * rng.normal(size=16))
    return G.astype(np.float32), cams, q.astype(np.float32)


# references: experiments/matching_postprocessing (evaluate.py dba / masked_dba, research_matching.py diffuse)
def ref_dba(G, k, alpha):
    S = G @ G.T
    top = np.argsort(-S, 1)[:, : k + 1]
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    return unit((G[top] * w[..., None]).sum(1))


def ref_masked_dba(gallery, cameras, k, alpha):
    similarity = gallery @ gallery.T
    similarity[cameras[:, None] == cameras[None]] = -np.inf
    top = np.argsort(-similarity, axis=1)[:, :k]
    top = np.c_[np.arange(len(gallery)), top]
    weights = np.clip(np.take_along_axis(gallery @ gallery.T, top, axis=1), 0, None) ** alpha
    return unit((gallery[top] * weights[..., None]).sum(1))


def ref_diffuse(query, gallery, k, kq, alpha, rounds):
    similarity = np.clip(gallery @ gallery.T, 0, None) ** 3
    np.fill_diagonal(similarity, 0)
    neighbors = np.argsort(-similarity, axis=1)[:, :min(k, len(gallery) - 1)]
    affinity = np.zeros_like(similarity)
    np.put_along_axis(affinity, neighbors, np.take_along_axis(similarity, neighbors, 1), 1)
    affinity = (affinity + affinity.T) / 2
    scale = 1 / np.sqrt(np.maximum(affinity.sum(1), 1e-12))
    graph = torch.from_numpy(scale[:, None] * affinity * scale[None, :]).to_sparse_coo()
    initial = np.clip(query @ gallery.T, 0, None) ** 3
    neighbors = np.argsort(-initial, axis=1)[:, :min(kq, len(gallery))]
    seeds = np.zeros_like(initial)
    np.put_along_axis(seeds, neighbors, np.take_along_axis(initial, neighbors, 1), 1)
    seeds /= np.maximum(seeds.sum(1, keepdims=True), 1e-12)
    restart = torch.from_numpy(seeds.T.copy())
    scores = restart.clone()
    for _ in range(rounds):
        scores = alpha * torch.sparse.mm(graph, scores) + (1 - alpha) * restart
    return scores.numpy().T


def run(method, G, cams, q, params, allowed=None):
    return matching.score(method, q, matching.prepare(method, G, cams, params), allowed)


def test_cosine_is_the_scoring_of_vehicle_search(data):
    G, cams, q = data
    idx = SimpleNamespace(embeddings=G, manifest=dict(matching=dict(method="cosine", params={})))
    assert np.array_equal(run("cosine", G, cams, q, {}), search.score(q, idx)[0].astype(np.float64))


@pytest.mark.parametrize("method, params", [("camera_mean", dict(strength=0)), ("dba", dict(k=0, alpha=1)),
                                            ("xcam_dba", dict(k=0, alpha=3)), ("alpha_qe", dict(k=0, alpha=1)),
                                            ("camera_mean_xcam_dba", dict(strength=0, k=0, alpha=1))])
def test_settings_that_reduce_to_cosine(data, method, params):
    G, cams, q = data
    assert np.allclose(run(method, G, cams, q, params), run("cosine", G, cams, q, {}), atol=1e-6)


def test_centering_and_camera_mean(data):
    G, cams, q = data
    G64, q64 = G.astype(np.float64), q.astype(np.float64)
    m = G64.mean(0)
    assert np.allclose(run("centering", G, cams, q, {}), unit(G64 - m) @ unit(q64 - m))
    Gc = G64.copy()
    for c in np.unique(cams):
        Gc[cams == c] -= 0.5 * G64[cams == c].mean(0)
    assert np.allclose(run("camera_mean", G, cams, q, dict(strength=0.5)), unit(Gc) @ unit(q64 - 0.5 * m))


@pytest.mark.parametrize("k, alpha", [(2, 1), (3, 3), (5, 3)])
def test_dba_agrees_with_matching_postprocessing(data, k, alpha):
    G, cams, q = data
    G64 = G.astype(np.float64)
    assert np.allclose(run("dba", G, cams, q, dict(k=k, alpha=alpha)), ref_dba(G64, k, alpha) @ q)
    assert np.allclose(run("xcam_dba", G, cams, q, dict(k=k, alpha=alpha)), ref_masked_dba(G64, cams, k, alpha) @ q)


def test_xcam_dba_agrees_with_vehicle_search_also_with_few_cross_camera_sightings():
    """The experiment's cross-camera DBA is the matching method xcam_dba of vehicle_search for one scenario, including rows
    with fewer than k sightings in other cameras (only those are added)."""
    from vehicle_search.search import xcam_dba_gallery

    rng = np.random.default_rng(3)
    for cams in (np.array(["c1"] * 5 + ["c2"]), np.array(["c1", "c2", "c3"] * 10)):
        G = unit(rng.normal(size=(len(cams), 16)))
        for k, alpha in ((3, 3), (5, 1), (12, 3)):
            ref = xcam_dba_gallery(G, ["S05"] * len(cams), cams, k, alpha)
            assert np.allclose(matching.prepare("xcam_dba", G, cams, dict(k=k, alpha=alpha))["G"], ref, atol=1e-12)
            Gc, _ = matching._camera_mean(G, cams, 0.5)
            st = matching.prepare("camera_mean_xcam_dba", G, cams, dict(strength=0.5, k=k, alpha=alpha))
            assert np.allclose(st["G"], xcam_dba_gallery(Gc, ["S05"] * len(cams), cams, k, alpha), atol=1e-12)


@pytest.mark.parametrize("method, params", [("dba", dict(k=3, alpha=0)), ("xcam_dba", dict(k=3, alpha=0)),
                                            ("camera_mean_xcam_dba", dict(strength=0.5, k=3, alpha=0)), ("alpha_qe", dict(k=3, alpha=0)),
                                            ("xcam_dba", dict(k=3, alpha=-1))])
def test_weight_exponent_must_be_positive(data, method, params):
    """The weights max(cosine, 0) ** alpha: at alpha = 0 NumPy gives 0 ** 0 = 1 to neighbours of negative cosine."""
    G, cams, _ = data
    with pytest.raises(ValueError, match="alpha must be > 0"):
        matching.prepare(method, G, cams, params)


def test_every_grid_uses_a_positive_weight_exponent():
    for m in ("dba", "xcam_dba", "camera_mean_xcam_dba", "alpha_qe"):
        assert all(p["alpha"] > 0 for p in matching.METHODS[m][2]), m


def test_alpha_qe_and_its_restriction(data):
    G, cams, q = data
    G64, q64 = G.astype(np.float64), q.astype(np.float64)
    s = G64 @ q64
    top = np.argsort(-s)[:3]
    expect = G64 @ unit(q64 + (np.clip(s[top], 0, None) ** 3) @ G64[top])
    assert np.allclose(run("alpha_qe", G, cams, q, dict(k=3, alpha=3)), expect)
    allowed = cams != cams[top[0]]
    top = np.flatnonzero(allowed)[np.argsort(-s[allowed])[:3]]
    expect = G64 @ unit(q64 + (np.clip(s[top], 0, None) ** 3) @ G64[top])
    assert np.allclose(run("alpha_qe", G, cams, q, dict(k=3, alpha=3), allowed), expect)


@pytest.mark.parametrize("k, kq, alpha", [(5, 5, 0.5), (10, 25, 0.95)])
def test_diffusion_agrees_with_matching_postprocessing(data, k, kq, alpha):
    G, cams, q = data
    G64, q64 = G.astype(np.float64), q.astype(np.float64)
    ref = ref_diffuse(q64[None], G64, k, kq, alpha, 25)[0]
    assert np.allclose(run("diffusion", G, cams, q, dict(k=k, kq=kq, alpha=alpha, rounds=25)), ref, atol=1e-12)


def test_k_reciprocal_single_query_equals_batch_form_when_the_query_enters_no_sighting_structure():
    """Tight clusters of 12 sightings (more than k1 + 1) plus their antipodes: a query between the clusters is not among
    the k1 + 1 nearest of any sighting and not the farthest point of any row, so both forms must agree."""
    rng = np.random.default_rng(1)
    centres = unit(rng.normal(size=(4, 16)))
    C = unit(np.repeat(centres, 12, 0) + 0.02 * rng.normal(size=(48, 16)))
    G = np.r_[C, -C]
    cams = np.array([f"c{i % 4}" for i in range(len(G))])
    q = unit(centres[0] + centres[1] + 0.5 * rng.normal(size=16))
    for k1, k2, lam in ((10, 3, 0.3), (10, 6, 0.6), (8, 1, 0.3)):
        st = matching.prepare("k_reciprocal", G, cams, dict(k1=k1, k2=k2, lam=lam))
        d = np.clip(2 - 2 * G @ q, 0, None)
        assert (d > st["kth"]).all()  # the query is not among the k1 + 1 nearest of any sighting
        assert np.allclose(matching.score("k_reciprocal", q, st), matching.k_reciprocal_exact(q, G, k1, k2, lam), atol=1e-12)


def test_k_reciprocal_ranks_the_query_vehicle_first(data):
    G, cams, q = data
    s = run("k_reciprocal", G, cams, q, dict(k1=4, k2=2, lam=0.3))
    assert set(np.argsort(-s)[:3]) <= set(range(15, 20))  # sightings of vehicle 3
    assert np.isfinite(matching.k_reciprocal_exact(q, G, 4, 2, 0.3)).all()


def test_every_method_scores_one_query_from_the_gallery_alone(data):
    """The offline part sees only the gallery; scoring a query twice, or after other queries, gives the same scores."""
    G, cams, q = data
    other = unit(np.random.default_rng(5).normal(size=16)).astype(np.float32)
    for m, (_, _, grid, _) in matching.METHODS.items():
        st = matching.prepare(m, G, cams, grid[-1])
        a = matching.score(m, q, st)
        matching.score(m, other, st)
        assert np.array_equal(a, matching.score(m, q, st)), m
