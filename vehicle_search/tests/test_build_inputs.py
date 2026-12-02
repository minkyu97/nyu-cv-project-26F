"""build() checks its inputs before any stage runs, and the default output name of a subset build differs from that of
the full build. A small fake dataset tree (synthetic videos and ROI masks) is enough: every case fails before the models
are loaded."""
import os

import cv2
import numpy as np
import pytest

from vehicle_search import build_index, config


@pytest.fixture
def root(tmp_path):
    for cam, n in (("c006", 12), ("c007", 8)):
        d = tmp_path / "data" / "validation" / "S02" / cam
        d.mkdir(parents=True)
        cv2.imwrite(str(d / "roi.jpg"), np.full((48, 64), 255, np.uint8))
        w = cv2.VideoWriter(str(d / "vdo.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for i in range(n):
            w.write(np.full((48, 64, 3), 10 * i, np.uint8))
        w.release()
    (tmp_path / "data" / "cam_timestamp").mkdir()
    (tmp_path / "data" / "cam_timestamp" / "S02.txt").write_text("c006 0\nc007 0.061\n")
    return tmp_path / "data"


def run(root, tmp_path, scenarios=("S02",), **kw):
    cfg = config.load_config(overrides={"paths": {"dataset": str(root), "cache": str(tmp_path / "cache")}})
    return build_index.build(cfg, list(scenarios), kw.pop("out", str(tmp_path / "idx")), **kw)


def test_output_must_be_an_index_or_empty(root, tmp_path):
    (tmp_path / "cache" / "detections").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="neither an index nor an empty directory"):
        run(root, tmp_path, out=str(tmp_path / "cache"))
    assert (tmp_path / "cache" / "detections").is_dir()


def test_frame_range(root, tmp_path):
    for frames in ((0, 300), (10, 5)):
        with pytest.raises(ValueError, match="invalid frame range"):
            run(root, tmp_path, frames=frames)
    # c006 has 12 frames, c007 only 8: a range starting at frame 10 is refused for c007 before c006 is processed
    with pytest.raises(ValueError, match=r"frame range 10-20 starts after the last frame of S02 c007 \(8 frames\)"):
        run(root, tmp_path, frames=(10, 20))
    assert not (tmp_path / "cache").exists()  # no stage ran


def test_scenarios_cameras_offsets_and_gt(root, tmp_path):
    with pytest.raises(ValueError, match="distinct names"):
        run(root, tmp_path, scenarios=("S02", "S02"))
    with pytest.raises(ValueError, match="distinct names"):
        run(root, tmp_path, scenarios=("S07",))
    with pytest.raises(ValueError, match="no camera c099"):
        run(root, tmp_path, cameras=["c099"])
    (root / "cam_timestamp" / "S02.txt").write_text("c006 0\n")
    with pytest.raises(ValueError, match="no time offset in cam_timestamp for S02 c007"):
        run(root, tmp_path)
    (root / "cam_timestamp" / "S02.txt").write_text("c006 0\nc007 0.061\n")
    (root / "validation" / "S02" / "c006" / "gt").mkdir()
    (root / "validation" / "S02" / "c006" / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,-1,-1,-1\n")
    with pytest.raises(ValueError, match="no gt/gt.txt for S02 c007"):
        run(root, tmp_path, with_gt=True)


def test_roi_masks(root, tmp_path):
    os.remove(root / "validation" / "S02" / "c007" / "roi.jpg")
    with pytest.raises(FileNotFoundError, match="ROI mask .*c007.* is missing or unreadable"):
        run(root, tmp_path)
    (root / "validation" / "S02" / "c007" / "roi.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(FileNotFoundError, match="missing or unreadable"):
        run(root, tmp_path)
    assert not (tmp_path / "cache").exists()


def test_default_output_name_includes_the_subset(monkeypatch):
    out = build_index.default_out("/c", "default", ["S02"], ["c006"], (1, 300))
    assert out == os.path.join("/c", "indexes", "default_S02_c006_f1-300")
    assert build_index.default_out("/c", "default", ["S05"]) == os.path.join("/c", "indexes", "default_S05")
    assert build_index.default_out("/c", None, ["S02", "S05"], None, (5, 9)) == os.path.join("/c", "indexes", "S02_S05_f5-9")
    seen = {}
    monkeypatch.setattr(build_index, "build", lambda cfg, scen, out, cams, frames, gt: seen.update(out=out))
    monkeypatch.setattr("sys.argv", ["build_index", "--scenarios", "S02", "--cameras", "c006", "--frames", "1", "300"])
    build_index.main()
    assert seen["out"].endswith(os.path.join("indexes", "default_S02_c006_f1-300"))
