"""Check reference parity, graph behavior and camera alignment before evaluation."""

import ast
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from evaluate import l2n
from research_matching import camera_mean, cheb_gr, diffuse

REFERENCE = Path("cache/research-20261130/Fast-GCR/utils/re_ranking.py")


class ResearchMatchingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        self.query = l2n(rng.normal(size=(12, 8)))
        self.gallery = l2n(rng.normal(size=(12, 8)))
        self.cameras = np.repeat(["a", "b", "c"], 4)

    @unittest.skipUnless(REFERENCE.exists(), "Clone the pinned Fast-GCR source for official parity")
    def test_cheb_matches_reviewed_official_function(self):
        # Load only the reviewed numerical function, not the repository's imports.
        tree = ast.parse(REFERENCE.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fast_mergesetfeat4")
        namespace = dict(torch=torch, np=np, time=time)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(REFERENCE), "exec"), namespace)
        cfg = SimpleNamespace(GCR=SimpleNamespace(WITH_GPU=False, BETA1=0.1, BETA2=0.1,
            LAMBDA1=1, LAMBDA2=1, SCALE=1, MODE="sym"), COMMON=SimpleNamespace(VERBOSE=False))
        features = torch.from_numpy(np.concatenate([self.query, self.gallery]))
        for _ in range(2):
            features = namespace["fast_mergesetfeat4"](cfg, features, np.zeros((24, 2)))
        expected = (features[:12] @ features[12:].T).numpy()
        observed = cheb_gr(self.query, self.gallery, lam=1, beta=0.1, rounds=2)
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)

    def test_tracklet_permutation_preserves_results(self):
        permutation = np.random.default_rng(3).permutation(12)
        inverse = np.argsort(permutation)
        for method, params in [(cheb_gr, dict(lam=1, beta=0.1, rounds=2)),
                               (diffuse, dict(k=3, kq=3, alpha=0.5, rounds=25))]:
            original = method(self.query, self.gallery, **params)
            permuted = method(self.query[permutation], self.gallery[permutation], **params)
            np.testing.assert_allclose(permuted[inverse][:, inverse], original, atol=1e-12, rtol=0)
        before = camera_mean(self.query, self.gallery, self.cameras, strength=0.5)
        after = camera_mean(self.query[permutation], self.gallery[permutation], self.cameras[permutation], strength=0.5)
        for expected, observed in zip(before, after, strict=True):
            np.testing.assert_allclose(observed[inverse], expected, atol=1e-12, rtol=0)

    def test_diffusion_matches_two_node_closed_form(self):
        angles = np.array([0, 0.1, 1.5, 1.6])
        gallery = np.c_[np.cos(angles), np.sin(angles)]
        observed = diffuse(gallery[:1], gallery, k=1, kq=1, alpha=0.5, rounds=100)
        # The symmetric k=1 graph is two disjoint pairs; restart occurs at node 0.
        np.testing.assert_allclose(observed, [[2 / 3, 1 / 3, 0, 0]], atol=1e-12, rtol=0)

    def test_zero_strength_and_isolated_vectors_remain_finite(self):
        query, gallery = camera_mean(self.query, self.gallery, self.cameras, strength=0)
        np.testing.assert_allclose(query, self.query, atol=1e-12, rtol=0)
        np.testing.assert_allclose(gallery, self.gallery, atol=1e-12, rtol=0)
        identity = np.eye(4)
        np.testing.assert_allclose(cheb_gr(identity, identity, lam=4, beta=0.05, rounds=2), identity)
        zero = diffuse(-identity, identity, k=1, kq=1, alpha=0.95, rounds=25)
        self.assertTrue(np.isfinite(zero).all())
        np.testing.assert_array_equal(zero, 0)

    def test_unknown_query_camera_uses_no_query_camera_alignment(self):
        params = dict(strength=0.75, query_camera_known=False)
        query, gallery = camera_mean(self.query, self.gallery, self.cameras, **params)
        perm = np.random.default_rng(7).permutation(12)
        moved_query, same_gallery = camera_mean(self.query[perm], self.gallery, self.cameras, **params)
        np.testing.assert_allclose(moved_query, query[perm], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(same_gallery, gallery)


if __name__ == "__main__":
    unittest.main()
