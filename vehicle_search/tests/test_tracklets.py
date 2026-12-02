"""Tracklet filter: minimum length, ROI share of the bottom-centre points, static-track rule."""
import numpy as np

from vehicle_search.tracklets import filter_tracklets

ROI = np.zeros((100, 200), bool)
ROI[:, :100] = True  # left half inside


def track(tid, n, x0, dx, y=40, w=20, h=10):
    """rows [frame, id, x, y, w, h, score, cls] of a box moving by dx per frame"""
    return np.array([[f + 1, tid, x0 + dx * f, y, w, h, 0.9, 2] for f in range(n)], float)


def test_filter_rules():
    tracks = np.concatenate([
        track(1, 20, 10, 1.0),     # moving inside the ROI: kept
        track(2, 9, 10, 1.0),      # too short
        track(3, 20, 120, 1.0),    # outside the ROI
        track(4, 20, 10, 0.0),     # static
        track(5, 20, 10, 0.35),    # moves 6.65 px: below 0.75 x height 10 = 7.5
        track(6, 20, 10, 0.5),     # moves 9.5 px: kept (>= 7.5)
    ])
    keep = filter_tracklets(tracks, ROI)
    assert list(keep) == [1, 6]
    assert (np.diff(keep[1][:, 0]) > 0).all()


def test_filter_parameters():
    tracks = np.concatenate([track(1, 9, 10, 1.0), track(2, 20, 85, 1.0)])  # track 2: bottom-centres x = 95 .. 114
    assert list(filter_tracklets(tracks, ROI, min_frames=5)) == [1]  # track 2: 5 of 20 points inside, 0.25 < 0.5
    assert list(filter_tracklets(tracks, ROI, min_frames=5, min_roi_share=0.25)) == [1, 2]
    assert list(filter_tracklets(tracks, ROI, min_frames=5, min_roi_share=0.3)) == [1]
    assert list(filter_tracklets(tracks, ROI, min_frames=5, min_move=10)) == []


def test_unsorted_rows_are_sorted_by_frame():
    t = track(7, 12, 10, 2.0)[::-1]
    assert filter_tracklets(t, ROI)[7][:, 0].tolist() == list(range(1, 13))
