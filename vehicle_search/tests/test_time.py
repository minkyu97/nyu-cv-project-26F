"""Synchronized time: camera offset from cam_timestamp/<scenario>.txt + (frame - 1) / fps."""
import os

import pytest

from vehicle_search import config, dataset

ROOT = config.project_path(config.DEFAULTS["paths"]["dataset"])


def test_sync_time_formula():
    assert dataset.sync_time(1, 10.0, 0.0) == 0.0
    assert dataset.sync_time(11, 10.0, 0.421) == pytest.approx(1.421)
    assert dataset.sync_time(9, 8.0, 8.492) == pytest.approx(9.492)  # an 8 fps camera (S03 c015)


def test_time_offsets_file(tmp_path):
    (tmp_path / "cam_timestamp").mkdir()
    (tmp_path / "cam_timestamp" / "S02.txt").write_text("c006 0\nc007 0.061\n\nc008 0.421\n")
    assert dataset.time_offsets(str(tmp_path), "S02") == {"c006": 0.0, "c007": 0.061, "c008": 0.421}


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="dataset not available")
def test_dataset_offsets_and_fps():
    assert dataset.time_offsets(ROOT, "S02")["c009"] == 0.660
    assert dataset.time_offsets(ROOT, "S04")["c036"] == 170.797
    assert set(dataset.time_offsets(ROOT, "S05")) == set(dataset.cameras(ROOT, "S05"))
    assert dataset.video_info(ROOT, "S03", "c015")["fps"] == 8.0
    assert dataset.video_info(ROOT, "S02", "c006")["fps"] == 10.0
