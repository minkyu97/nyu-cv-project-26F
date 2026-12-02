"""Tracklet filter: drop tracks that are short, mostly outside the ROI (bottom-centre points) or static (parked)."""
import numpy as np

VERSION = 1  # part of the tracklets cache key: bump when the logic of this stage changes


def filter_tracklets(tracks, roi, min_frames=10, min_roi_share=0.5, min_move=0.75):
    """tracks: rows [frame, id, x, y, w, h, ...]; roi: boolean mask (H, W).
    Kept: at least min_frames rows, at least min_roi_share of the bottom-centre points inside the ROI, and a box-centre
    displacement (diagonal of the bounding box of the centres) of at least min_move x the median box height.
    -> {track id: rows sorted by frame}, in increasing track id"""
    keep = {}
    H, W = roi.shape
    for tid in np.unique(tracks[:, 1]) if len(tracks) else []:
        t = tracks[tracks[:, 1] == tid]
        if len(t) < min_frames:
            continue
        bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
        by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
        if roi[by, bx].mean() < min_roi_share:
            continue
        c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
        if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
            continue
        keep[int(tid)] = t[np.argsort(t[:, 0])]
    return keep
