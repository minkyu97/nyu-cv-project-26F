"""Candidate frames, crop geometry, selection and aggregation of candidate embeddings."""
import numpy as np
import pytest

from vehicle_search.crops import aggregate, crop, evenly, select


def test_evenly_spaced_candidates():
    rows = np.arange(100)[:, None]
    assert evenly(rows, 30)[:, 0].tolist() == np.linspace(0, 99, 30).round().astype(int).tolist()
    assert evenly(rows[:7], 30).shape[0] == 7


def test_crop_margin_clip_and_resize():
    frame = np.zeros((100, 200, 3), np.uint8)
    assert crop(frame, (10, 10, 40, 20), 0.05, 512).shape == (22, 44, 3)        # 5 % margin on each side
    assert crop(frame, (190, 90, 40, 20), 0.05, 512).shape == (11, 12, 3)      # clipped to the frame
    assert crop(frame, (0, 0, 5, 30), 0.05, 512) is None                       # side below 8 px
    assert max(crop(frame, (0, 0, 200, 100), 0.0, 50).shape[:2]) == 50          # longest side capped


def test_select_largest_and_uniform():
    area = np.array([5.0, 1.0, 9.0, 9.0, 3.0, 7.0])
    assert select(area, "largest", 3).tolist() == [2, 3, 5]  # ties keep frame order
    assert select(area, "uniform", 3).tolist() == [1, 3, 5]
    assert select(area, "uniform", 1).tolist() == [3]        # the middle candidate
    assert select(area, "largest", 10).tolist() == list(range(6))
    with pytest.raises(ValueError):
        select(area, "random", 2)


def test_aggregate_area_weighted_and_mean():
    E = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    v = aggregate(E, [3.0, 1.0], "area")
    assert np.allclose(v, np.array([3, 1]) / np.sqrt(10))
    assert np.allclose(aggregate(E, [3.0, 1.0], "mean"), np.array([1, 1]) / np.sqrt(2))
    assert np.isclose(np.linalg.norm(v), 1.0)
    with pytest.raises(ValueError):
        aggregate(E, [1.0, 1.0], "max")
