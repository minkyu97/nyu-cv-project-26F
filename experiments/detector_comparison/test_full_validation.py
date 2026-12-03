"""Regression checks for full-validation scope, continuation and result comparison."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import benchmark
import compare_full_validation as comparison


class FullValidationTest(unittest.TestCase):
    def test_camera_metadata(self):
        report, _ = comparison.read_report(comparison.RESULTS / "runs", "rtdetrv2-r50")
        with TemporaryDirectory() as directory:
            dataset = Path(directory)
            (dataset / "cam_framenum").mkdir()
            for scene, cameras in report["windows"].items():
                lines = []
                for camera, (_, count) in cameras.items():
                    lines.append(f"{camera} {count}\n")
                    path = dataset / "validation" / scene / camera
                    (path / "gt").mkdir(parents=True)
                    (path / "vdo.avi").touch()
                    (path / "gt/gt.txt").touch()
                (dataset / "cam_framenum" / f"{scene}.txt").write_text("".join(lines))
            windows = benchmark.full_validation_windows(dataset)
            self.assertEqual(json.loads(json.dumps(windows)), report["windows"])
            (dataset / "validation/S05/c036/vdo.avi").unlink()
            with self.assertRaises(FileNotFoundError):
                benchmark.full_validation_windows(dataset)

    def test_resume_checks_saved_camera_hash_and_configuration(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            windows = {"S02": {"c006": (1, 2), "c007": (1, 2)}}
            fresh = {
                "model": "rtdetrv2-r50",
                "scope": "full-validation",
                "device": "cuda",
                "dtype": "float16",
                "batch": 8,
                "torch": "2.9.0",
                "gpu": "NVIDIA L40S",
                "weights": {"revision": "pinned"},
            }
            raw = out / "S02_c006.npy"
            np.save(raw, np.zeros((1, 7), dtype=np.float32))
            report = dict(
                fresh,
                windows=windows,
                camera_results={"S02/c006": {"frames": 2}},
                input_sha256={"S02/c006": benchmark.sha256(raw)},
            )
            benchmark.save_report(report, out)
            resumed = benchmark.load_resume_report(out, fresh, windows)
            self.assertEqual(set(resumed["camera_results"]), {"S02/c006"})
            self.assertEqual(resumed["resume_history"][0]["completed_cameras"], ["S02/c006"])
            self.assertFalse((out / "result.json.tmp").exists())
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                benchmark.load_resume_report(out, dict(fresh, batch=4), windows)
            np.save(raw, np.ones((1, 7), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Invalid saved camera"):
                benchmark.load_resume_report(out, fresh, windows)

    def test_comparison_matches_committed_reports(self):
        rows = comparison.collect(comparison.BASELINE, comparison.RESULTS / "runs")
        self.assertEqual([r["model"] for r in rows], ["dfine-x", "ecdet-s", "rtdetrv4-m", "rtdetrv2-r50"])
        self.assertEqual(rows, json.loads((comparison.RESULTS / "summary.json").read_text()))
        self.assertEqual(comparison.render_report(rows), (comparison.RESULTS / "README.md").read_text())
        provenance = json.loads((comparison.RESULTS / "provenance.json").read_text())
        for filename, expected in provenance["verified_reports"].items():
            self.assertEqual(benchmark.sha256(comparison.RESULTS / "runs" / filename), expected)
        current, _ = comparison.read_report(comparison.RESULTS / "runs", "dfine-x")
        incomplete = copy.deepcopy(current)
        incomplete["camera_results"].pop("S05/c036")
        with self.assertRaisesRegex(ValueError, "Incomplete camera output"):
            comparison.verify(incomplete, "dfine-x", "full-validation")


if __name__ == "__main__":
    unittest.main()
