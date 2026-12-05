"""The time gate `range` of link.py (camera-pair travel-time prior of experiments/travel_time) and its table
(range_prior.py): allowed and refused pairs, the fallback window of camera pairs without a learned range and of one
camera, the direction, validation, storage in an index, the learning from GT, and the stored S04 table. CPU only."""
import json
import os

import numpy as np
import pytest
from test_link import build, random_specs, unit, violations

from vehicle_search import config, dataset, link, range_prior
from vehicle_search.index import load_index

ROOT = config.project_path(config.DEFAULTS["paths"]["dataset"])
# c1 -> c2 learned from 20 s to 30 s: widened by 10 + 0.25 * 10 = 12.5 s to [7.5, 42.5]; c2 -> c1 mirrored; c3 unseen
TABLE = dict(window_seconds=15.0, margin_seconds=10.0, margin_fraction=0.25,
             ranges={"c1": {"c2": [20.0, 30.0]}, "c2": {"c1": [-30.0, -20.0]}})


def spec(cam, tid, start, end, e):
    """A sighting from start to end seconds (frames at 10 FPS)."""
    return ("S01", cam, tid, int(round(start * 10)) + 1, int(round(end * 10)) + 1, e)


def time_ok(a, b, table, directed=True):
    """Scalar reference: the rule of experiments/travel_time (time_ok) on two sighting records, a -> b."""
    d = (b["start_time"] + b["end_time"]) / 2 - (a["start_time"] + a["end_time"]) / 2
    r = table["ranges"].get(a["camera"], {}).get(b["camera"])
    if r is None:
        return max(0.0, b["start_time"] - a["end_time"], a["start_time"] - b["end_time"]) <= table["window_seconds"]
    m = table["margin_seconds"] + table["margin_fraction"] * (r[1] - r[0])
    return r[0] - m <= d <= r[1] + m or (not directed and r[0] - m <= -d <= r[1] + m)


def test_allowed_and_refused_pairs(tmp_path):
    v = unit(0, 1, 2, 3, 4)
    # c1 centred at 5 s; c2 centred at 45 s (travel 40 s: inside [7.5, 42.5]), 55 s (50 s: beyond it) and 10 s (5 s:
    # below it, although the two overlap in time)
    idx = build(tmp_path / "i", [spec("c1", 1, 0, 10, v[0]), spec("c2", 1, 40, 50, v[1]), spec("c2", 2, 50, 60, v[2]),
                                 spec("c2", 3, 5, 15, v[3])])
    ok = link.RangeGate(TABLE).allowed(idx.sightings)
    assert ok[0, 1:].tolist() == [True, False, False]
    assert np.array_equal(ok, ok.T)
    # the gate decides the linking: everything is similar, only the allowed pair c1-c2 #1 is linked
    assert link.link(idx, "components", 0.9, gate=link.RangeGate(TABLE)).tolist() == [0, 0, 1, 2]
    assert link.link(idx, "components", 0.9, gate=dict(name="range", params=dict(table=TABLE))).tolist() == [0, 0, 1, 2]
    # the widened bounds are inclusive: travel times of exactly 7.5 s and 42.5 s are allowed, 42.6 s is not
    idx = build(tmp_path / "j", [spec("c1", 1, 0, 10, v[0]), spec("c2", 1, 7.5, 17.5, v[1]), spec("c2", 2, 42.5, 52.5, v[2]),
                                 spec("c2", 3, 42.6, 52.6, v[3])])
    assert link.RangeGate(TABLE).allowed(idx.sightings)[0, 1:].tolist() == [True, True, False]


def test_unseen_pair_and_same_camera_use_the_window(tmp_path):
    v = unit(0, 1, 2, 3, 4)
    # c3 has no learned range: gap <= 15 s allowed (5 s, 15 s), 16 s refused; the same for two sightings of c1
    idx = build(tmp_path / "i", [spec("c1", 1, 0, 10, v[0]), spec("c3", 1, 15, 20, v[1]), spec("c3", 2, 25, 30, v[2]),
                                 spec("c3", 3, 26, 30, v[3]), spec("c1", 2, 26, 30, v[4])])
    ok = link.RangeGate(TABLE).allowed(idx.sightings)
    assert ok[0, 1:].tolist() == [True, True, False, False]
    g = link.link(idx, "components", 0.9, gate=link.RangeGate(TABLE))
    assert g[3] != g[0] and g[4] != g[0] and g[1] == g[0]
    # the same-camera constraint still applies: overlapping sightings of one camera are never linked
    idx = build(tmp_path / "j", [spec("c3", 1, 0, 10, v[0]), spec("c3", 2, 5, 15, v[1])])
    assert link.RangeGate(TABLE).allowed(idx.sightings)[0, 1]
    assert link.link(idx, "components", 0.0, gate=link.RangeGate(TABLE)).tolist() == [0, 1]


def test_direction(tmp_path):
    v = unit(0, 1)
    # c2 seen 40 s before c1: c1 -> c2 is -40 s, outside [7.5, 42.5] (and c2 -> c1 = +40 s outside [-42.5, -7.5])
    idx = build(tmp_path / "i", [spec("c1", 1, 40, 50, v[0]), spec("c2", 1, 0, 10, v[1])])
    assert not link.RangeGate(TABLE).allowed(idx.sightings)[0, 1]
    assert link.RangeGate(TABLE, directed=False).allowed(idx.sightings)[0, 1]
    assert link.link(idx, "components", 0.9, gate=link.RangeGate(TABLE)).tolist() == [0, 1]
    assert link.link(idx, "components", 0.9, gate=dict(name="range", params=dict(table=TABLE, directed=False))).tolist() == [0, 0]


def test_gate_equals_the_scalar_rule_on_random_indexes(tmp_path):
    table = dict(window_seconds=40.0, margin_seconds=10.0, margin_fraction=0.25,
                 ranges={"c1": {"c2": [5.0, 60.0], "c3": [-20.0, 10.0]}, "c2": {"c1": [-60.0, -5.0]}, "c3": {"c1": [-10.0, 20.0]}})
    idx = build(tmp_path / "i", random_specs(80, cams=("c1", "c2", "c3", "c4"), seed=7))
    for directed in (True, False):
        ok = link.RangeGate(table, directed).allowed(idx.sightings)
        ref = np.array([[time_ok(a, b, table, directed) for b in idx.sightings] for a in idx.sightings])
        assert np.array_equal(ok, ref) and np.array_equal(ok, ok.T)
        assert 0 < ok.mean() < 1
        for method, k in (("components", None), ("average", None), ("mutual_knn", 3)):
            assert violations(idx, link.link(idx, method, 0.0, k, link.RangeGate(table, directed))) == 0


def test_invalid_tables_and_parameters():
    bad = [dict(TABLE, window_seconds=-1.0), dict(TABLE, margin_fraction=float("nan")), {k: TABLE[k] for k in ("ranges",)},
           dict(TABLE, ranges={"c1": {"c2": [20.0, 30.0]}}),                       # c2 -> c1 missing
           dict(TABLE, ranges={"c1": {"c2": [20.0, 30.0]}, "c2": {"c1": [-31.0, -20.0]}}),  # not mirrored
           dict(TABLE, ranges={"c1": {"c2": [30.0, 20.0]}, "c2": {"c1": [-20.0, -30.0]}}),  # lo > hi
           dict(TABLE, ranges={"c1": {"c1": [0.0, 1.0]}}), dict(TABLE, ranges={"c1": {"c2": [1.0]}})]
    for table in bad:
        with pytest.raises(ValueError, match="range"):
            link.RangeGate(table)
        with pytest.raises(ValueError):
            link.make_gate(dict(name="range", params=dict(table=table)))
    with pytest.raises(ValueError, match="directed"):
        link.RangeGate(TABLE, directed="yes")
    with pytest.raises(ValueError, match="takes the parameters"):
        link.make_gate(dict(name="range", params=dict(prior=TABLE)))


def test_range_linking_is_stored_and_reloaded(tmp_path):
    idx = build(tmp_path / "i", random_specs(40, cams=("c1", "c2", "c3"), seed=4))
    table = dict(TABLE, learned_from="S04", apply_to=["S05"])  # extra fields of a stored table are not part of the gate
    g = link.link(idx, "average", 0.3, gate=link.RangeGate(table, directed=False))
    loaded = link.write_linking(idx.path, g, "average", 0.3, gate=link.RangeGate(table, directed=False))
    assert loaded.manifest["linking"]["gate"] == dict(name="range", params=dict(table=TABLE, directed=False))
    assert np.array_equal(load_index(idx.path).groups, g)
    stored = link.make_gate(loaded.manifest["linking"]["gate"])
    assert np.array_equal(link.link(loaded, "average", 0.3, gate=stored), g)


def test_learn_from_gt(tmp_path, monkeypatch, capsys):
    """Two vehicles in three cameras; offsets c1 0 s, c2 5 s, c3 10 s; 10 FPS. The table is meant for S05 (c1, c2, c4)."""
    root = tmp_path / "data"
    gt = {"c1": [(1, 1), (11, 1), (1, 2), (21, 2)],      # vehicle 1: 0-1 s; vehicle 2: 0-2 s
          "c2": [(101, 1), (111, 1), (201, 2), (221, 2)],  # vehicle 1: 15-16 s; vehicle 2: 25-27 s
          "c3": [(1, 2), (11, 2)]}                         # vehicle 2: 10-11 s
    for cam, rows in gt.items():
        (root / "train" / "S04" / cam / "gt").mkdir(parents=True)
        (root / "train" / "S04" / cam / "gt" / "gt.txt").write_text("".join(f"{f},{i},1,1,5,5,1,-1,-1,-1\n" for f, i in rows))
    for cam in ("c1", "c2", "c4"):
        (root / "validation" / "S05" / cam).mkdir(parents=True)
    (root / "cam_timestamp").mkdir()
    (root / "cam_timestamp" / "S04.txt").write_text("c1 0\nc2 5\nc3 10\n")
    monkeypatch.setattr(dataset, "video_info", lambda r, s, c: dict(fps=10.0, frame_count=1000, width=64, height=48))
    t = range_prior.learn(str(root), "S04", ["S05"])
    # centres: v1 c1 0.5, c2 15.5; v2 c1 1.0, c2 26.0, c3 10.5
    assert t["ranges"] == {"c1": {"c2": [15.0, 25.0], "c3": [9.5, 9.5]}, "c2": {"c1": [-25.0, -15.0], "c3": [-15.5, -15.5]},
                           "c3": {"c1": [-9.5, -9.5], "c2": [15.5, 15.5]}}
    gaps = [14.0, 14.0, 23.0, 23.0, 8.0, 8.0, 14.0, 14.0]  # every ordered pair of one vehicle in two cameras
    assert t["window_seconds"] == pytest.approx(np.percentile(gaps, 99))
    assert t["counts"] == dict(vehicles=2, tracklets=5, same_vehicle_pairs=8, camera_pairs=6, camera_pairs_with_one_example=4)
    assert t["apply_to"] == ["S05"] and t["learned_from"] == "S04"
    link.RangeGate(t)  # a learned table is a valid gate table
    assert range_prior.coverage(t, ["c1", "c2", "c4"]) == (2, 6, [("c1", "c4"), ("c2", "c4"), ("c4", "c1"), ("c4", "c2")])
    path = tmp_path / "priors" / "range_s04.json"
    range_prior.main(["--scenario", "S04", "--apply-to", "S05", "--dataset", str(root), "--out", str(path)])
    assert json.loads(path.read_text()) == t
    assert json.loads(capsys.readouterr().out)["coverage"]["S05"] == dict(
        pairs_with_range=2, pairs=6, pairs_without_range=4, cameras_in_every_pair_without_range=["c4"])
    assert range_prior.table_for("S05", str(path.parent))[1] == t
    assert range_prior.table_for("S02", str(path.parent)) is None
    # other JSON files in the directory are not Range tables and are skipped
    (path.parent / "notes.json").write_text(json.dumps(dict(prior="kde", apply_to=["S05"])))
    (path.parent / "list.json").write_text("[1, 2]")
    assert range_prior.tables(str(path.parent)) == [(str(path), t)]
    assert range_prior.table_for("S05", str(path.parent))[1] == t


def test_stored_s04_table():
    found = range_prior.table_for("S05")
    assert found is not None and os.path.basename(found[0]) == "range_s04.json"
    t = found[1]
    assert t["learned_from"] == "S04" and t["apply_to"] == ["S05"] and round(t["window_seconds"], 1) == 148.8
    assert (t["margin_seconds"], t["margin_fraction"]) == (10.0, 0.25)
    assert t["counts"] == dict(vehicles=71, tracklets=319, same_vehicle_pairs=1872, camera_pairs=572, camera_pairs_with_one_example=324)
    link.RangeGate(t)
    s05 = ["c010", *(f"c{i:03d}" for i in range(16, 30)), *(f"c{i:03d}" for i in range(33, 37))]
    n, total, without = range_prior.coverage(t, s05)
    assert (n, total) == (306, 342) and all("c010" in p for p in without)
    assert range_prior.table_for("S02") is None


@pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "train", "S04")), reason="dataset not available")
def test_stored_table_is_learned_from_s04_gt():
    assert range_prior.learn(ROOT, "S04", ["S05"]) == range_prior.table_for("S05")[1]
