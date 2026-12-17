"""A synthetic index of nine sightings (no model, no video) and a query embedding with known cosines to them; the same
index with a linking of five groups for the Timeline tab."""
import math

import numpy as np
import pytest

from vehicle_search import link
from vehicle_search.index import FORMAT_VERSION, load_index, sighting_id, write_index

# (scenario, camera, track id, cosine to the query Q, synchronized start time); rows 3 and 4 tie exactly
SIGHTINGS = [("S05", "c010", 1, 0.95, 10.0), ("S05", "c010", 2, 0.30, 20.0), ("S05", "c011", 1, 0.80, 30.0),
             ("S05", "c011", 2, 0.70, 40.0), ("S05", "c012", 1, 0.70, 50.0), ("S05", "c012", 2, 0.60, 60.0),
             ("S05", "c012", 3, 0.55, 70.0), ("S05", "c013", 1, 0.50, 80.0), ("S02", "c006", 1, 0.90, 5.0)]
ORDER = [0, 8, 2, 3, 4, 5, 6, 7, 1]  # rows by decreasing cosine, ties in row order
Q = np.array([1, 0, 0], np.float32)
FRAMES = 12
# group of each row: g0 = rows 0, 2, 5 (c010 0.95, c011 0.80, c012 0.60); g1 = rows 1, 6 (0.30, 0.55); g2 = rows 3, 7
# (0.70, 0.50); g3 = row 4 (0.70); g4 = row 8 (S02, 0.90). Suggestions by the max group score: g0, g4, g2 (ties with g3 on
# 0.70; row 3 ranks before row 4), g3, g1; in S05 alone g0, g2, g3
GROUPS = [0, 1, 0, 2, 3, 0, 1, 2, 4]


def make_index(path, threshold=None, embedder=None):
    sightings, E, rows, off, thumbs = [], [], [], [0], {}
    for scen, cam, tid, c, t in SIGHTINGS:
        sid = sighting_id(scen, cam, tid)
        E.append([c, math.sqrt(1 - c * c), 0])
        f0 = int(t * 10) + 1
        rows.append(np.c_[np.arange(f0, f0 + FRAMES), np.tile([100, 120, 200, 150, 0.9], (FRAMES, 1))])
        off.append(off[-1] + FRAMES)
        sightings.append(dict(sighting_id=sid, scenario=scen, camera=cam, track_id=tid, first_frame=f0, last_frame=f0 + FRAMES - 1,
                              num_detections=FRAMES, start_time=t, end_time=round(t + (FRAMES - 1) / 10, 3),
                              embedding_frames=[f0], thumbnail=f"thumbs/{sid}.jpg"))
        thumbs[sid] = b"\xff\xd8 not a real jpeg"
    cams = sorted({(s, c) for s, c, *_ in SIGHTINGS})
    cameras = [dict(scenario=s, camera=c, frame_count=1000, frame_range=[1, 1000], fps=10.0, time_offset=0.0, width=1920,
                    height=1080, tracks=3, tracklets=3, sightings=sum((x[0], x[1]) == (s, c) for x in SIGHTINGS)) for s, c in cams]
    emb = embedder or {"name": "finetuned", "repo": "google/siglip2-base-patch16-384", "base": "siglip2_b_384",
                       "checkpoint": "ft.pt", "checkpoint_sha256": "ab" * 32}
    manifest = dict(format_version=FORMAT_VERSION, created_utc="2026-12-01T00:00:00Z", scenarios=["S05", "S02"], cameras=cameras,
                    counts=dict(cameras=len(cameras), sightings=len(sightings), boxes=off[-1]), config=dict(embedder={"name": emb["name"]}),
                    models=dict(embedder=emb), embedding_dim=3, matching=dict(method="cosine", params={}), threshold=threshold,
                    code=dict(git_commit=None, git_dirty=None))
    return load_index(write_index(str(path), manifest, sightings, np.array(E, np.float32), np.concatenate(rows), np.array(off), thumbs))


@pytest.fixture
def idx(tmp_path):
    return make_index(tmp_path / "idx")


def make_linked(path, threshold=None):
    return link.write_linking(make_index(path, threshold).path, np.array(GROUPS), "components", 0.5)


@pytest.fixture
def linked(tmp_path):
    return make_linked(tmp_path / "linked")


def thumb_url(path):
    return "/file=" + path
