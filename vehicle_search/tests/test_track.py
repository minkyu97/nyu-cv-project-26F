"""track_camera on synthetic boxes: the detection stand-in must provide what the ultralytics trackers read.
CPU only; imports ultralytics (and torch)."""
import numpy as np
import pytest


def test_bytetrack_follows_two_objects():
    pytest.importorskip("ultralytics")
    from vehicle_search import track

    rows = []
    for f in range(1, 21):  # rows [frame, x, y, w, h, score, cls]: two vehicles moving in opposite directions
        rows.append([f, 100 + 5 * f, 100, 40, 30, 0.9, 2])
        rows.append([f, 600 - 5 * f, 300, 50, 40, 0.8, 7])
    dets = np.array(rows, np.float32)
    out = track.track_camera(dets, (1, 20), track.resolve({"name": "bytetrack"}), {"enabled": False})
    assert out.ndim == 2 and out.shape[1] == 8
    assert set(out[:, 0].astype(int)) == set(range(1, 21))  # every frame
    ids = np.unique(out[:, 1]).astype(int).tolist()
    assert len(ids) == 2
    for tid in ids:
        t = out[out[:, 1] == tid]
        src = dets[np.isin(dets[:, 6], t[:, 7])]  # the input rows of this object (by class)
        assert len(t) == 20 and len(src) == 20
        assert np.abs(t[np.argsort(t[:, 0]), 2:6] - src[:, 1:5]).max() < 3  # tracker boxes follow the input boxes
