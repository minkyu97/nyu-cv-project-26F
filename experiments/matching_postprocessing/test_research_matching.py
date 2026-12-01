"""Check reference parity, graph behavior and camera alignment before evaluation."""

import ast
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from evaluate import l2n
from research_matching import camera_mean, cheb_gr, create_output, diffuse, load_pack, log_wandb, score

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "cache/references/Fast-GCR/utils/re_ranking.py"


class ResearchMatchingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        self.query = l2n(rng.normal(size=(12, 8)))
        self.gallery = l2n(rng.normal(size=(12, 8)))
        self.cameras = np.repeat(["a", "b", "c"], 4)

    @unittest.skipUnless(REFERENCE.exists(), "Clone the pinned Fast-GCR source for official parity")
    def test_cheb_matches_official_function(self):
        # Load the reference function without its optional repository dependencies.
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

    def test_unknown_method_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown matching method"):
            score("Cheb-GR", self.query, self.gallery, self.cameras, {}, dict(k=2, alpha=3))

    def test_existing_run_is_not_overwritten(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            create_output(out)
            saved = out / "summary.json"
            saved.write_text('original evidence\n')
            with self.assertRaises(FileExistsError):
                create_output(out)
            self.assertEqual(saved.read_text(), 'original evidence\n')

    def test_pack_metadata_and_alignment_are_checked(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "siglip2_b-fine_tuned-S02.npz"
            meta = dict(model="siglip2_b", phase="fine_tuned", split="S02",
                        tracklets=[dict(gid=i % 4, cam=str(i // 4)) for i in range(12)])
            np.savez(path, query=self.query, gallery=self.gallery, metadata=json.dumps(meta))
            _, query, gallery, _ = load_pack(Path(folder), "siglip2_b", "S02")
            np.testing.assert_array_equal(query, self.query)
            np.testing.assert_array_equal(gallery, self.gallery)
            for key, value in (("model", "dinov3_b"), ("phase", "baseline"), ("split", "S05")):
                bad = dict(meta, **{key: value})
                np.savez(path, query=self.query, gallery=self.gallery, metadata=json.dumps(bad))
                with self.assertRaisesRegex(ValueError, "metadata"):
                    load_pack(Path(folder), "siglip2_b", "S02")
            np.savez(path, query=self.query, gallery=self.gallery[:-1], metadata=json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "align"):
                load_pack(Path(folder), "siglip2_b", "S02")

    def test_existing_wandb_receipt_is_preserved(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("summary.json", "selection.json"):
                (out / name).write_text('{}')
            receipt = out / "wandb-run.json"
            receipt.write_text('{"id":"already-logged"}')
            with self.assertRaisesRegex(FileExistsError, "receipt"):
                log_wandb(out)
            self.assertEqual(json.loads(receipt.read_text())["id"], "already-logged")

    def test_training_rejects_existing_output_before_initialization(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            checkpoint = out / "training.json"
            checkpoint.write_text('{"epoch":5}')
            result = subprocess.run([sys.executable, str(HERE / "train.py"),
                "--base", "siglip2_b", "--crops", str(out / "crops"), "--out", str(out)],
                capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--out must be a new or empty directory", result.stderr)
            self.assertEqual(json.loads(checkpoint.read_text())["epoch"], 5)
            self.assertFalse((out / "wandb").exists())

    def test_wandb_receipt_requires_successful_finish(self):
        source = HERE / "results/runs/2026-11-30"
        for fail in (False, True):
            with self.subTest(finish_fails=fail), TemporaryDirectory() as folder:
                out = Path(folder)
                for name in ("summary.json", "selection.json"):
                    (out / name).write_bytes((source / name).read_bytes())
                receipt = out / "wandb-run.json"
                run = MagicMock(id="test-run", url="https://example.test/run", summary={})
                context = MagicMock()
                context.__enter__.return_value = run

                def finish(*_):
                    self.assertFalse(receipt.exists())
                    if fail:
                        raise RuntimeError("upload failed")
                    return False

                context.__exit__.side_effect = finish
                fake = SimpleNamespace(init=MagicMock(return_value=context), Table=MagicMock(), Artifact=MagicMock())
                with patch.dict(sys.modules, {"wandb": fake}), patch("builtins.print"):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "upload failed"):
                            log_wandb(out)
                        self.assertFalse(receipt.exists())
                    else:
                        log_wandb(out)
                        self.assertEqual(json.loads(receipt.read_text())["id"], "test-run")
                self.assertEqual(fake.init.call_args.kwargs["dir"], str(out))


if __name__ == "__main__":
    unittest.main()
