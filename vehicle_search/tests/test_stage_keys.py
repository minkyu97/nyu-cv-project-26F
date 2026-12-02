"""The detection key identifies the dataset by the real path of its root; every later key follows. Imports torch through
build_index.stages (embedder version); CPU only."""


def test_detection_key_identifies_the_dataset(tmp_path):
    from vehicle_search import build_index

    rc = dict(detector={"name": "yolo26x"}, nms={"enabled": False}, tracker={"name": "bytetrack"}, filter={}, crops={},
              embedder={"name": "siglip2_b_256"})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "a")
    keys = {d: [s.key for s in build_index.stages(str(tmp_path / "cache"), rc, None, str(tmp_path / d))] for d in ("a", "b", "link")}
    assert all(x != y for x, y in zip(keys["a"], keys["b"]))  # another copy of the dataset: no stage is reused
    assert keys["a"] == keys["link"]  # the same dataset through a symbolic link: same keys
