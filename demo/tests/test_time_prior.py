"""--time-prior: "off" keeps the stored linking and its suggestions; "range" re-links the loaded index in memory with the
camera-pair travel-time prior (the time gate `range` of vehicle_search.link), the suggestions use those groups, the index
directory is not written, and an index without a table for its scenario is refused."""
import json
import os

import numpy as np
import pytest
from conftest import GROUPS, Q, make_index, make_linked

import app
import render
import session as ss
from vehicle_search import link, range_prior

# c010 <-> c011 learned from 15 s to 25 s (widened to [2.5, 37.5]); every other pair: gap <= 5 s
TABLE = dict(prior="range", learned_from="S04", apply_to=["S02", "S05"], window_seconds=5.0, margin_seconds=10.0,
             margin_fraction=0.25, ranges={"c010": {"c011": [15.0, 25.0]}, "c011": {"c010": [-25.0, -15.0]}})


@pytest.fixture
def tables(tmp_path, monkeypatch):
    """A directory of prior tables in place of vehicle_search/priors -> function writing one table into it."""
    d = tmp_path / "priors"
    d.mkdir()
    monkeypatch.setattr(range_prior, "TABLES", str(d))

    def write(name, **changes):
        (d / name).write_text(json.dumps(dict(TABLE, **changes)))
    return write


def files(path):
    return {f: open(os.path.join(path, f), "rb").read() for f in ("manifest.json", "groups.json")}


def suggestions(index):
    """Groups and rows of the suggestions of the query Q without a cut."""
    s = ss.search(ss.Session(), index, Q, None, ss.Options(top_k=9))
    return [(g.group, g.rows) for g in s.suggestions.suggestions]


def test_default_is_off(tmp_path):
    _, args = app.parse_args(["--index", make_index(tmp_path / "idx").path])
    assert args.time_prior == "off"


def test_off_keeps_the_stored_linking(tmp_path, tables):
    tables("range_s04.json")
    idx = make_linked(tmp_path / "linked")
    before, manifest = suggestions(idx), dict(idx.manifest)
    assert app.apply_time_prior(idx, "off") is None
    assert idx.groups.tolist() == GROUPS and idx.manifest == manifest and suggestions(idx) == before
    assert render.TIME_PRIOR_FACT not in render.header(idx.manifest)


def test_range_relinks_in_memory(tmp_path, tables):
    tables("range_s04.json")
    idx = make_linked(tmp_path / "linked")
    on_disk, stored = files(idx.path), idx.manifest["linking"]
    done = app.apply_time_prior(idx, "range")
    want = link.link(idx, "components", 0.5, gate=link.RangeGate(TABLE))
    assert idx.groups.tolist() == want.tolist() != GROUPS
    e = idx.manifest["linking"]
    assert (e["method"], e["params"], e["group_score"], e["groups"]) == ("components", stored["params"], stored["group_score"],
                                                                          int(want.max()) + 1)
    assert e["gate"]["name"] == "range" and e["gate"]["params"]["directed"] is True
    assert done["table"] == "range_s04.json" and done["stored_gate"] == stored["gate"] and done["groups"] == e["groups"]
    assert files(idx.path) == on_disk  # nothing written
    # the suggestions are the groups of the re-linking
    for group, rows in suggestions(idx):
        assert sorted(rows) == np.flatnonzero(want == group).tolist()
    assert render.TIME_PRIOR_FACT in render.header(idx.manifest)


class Stop(Exception):
    pass


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """main() up to the building of the app (no model, no server) -> function(index path, prior) -> the index built."""
    built = []

    def build(searcher, dataset_root=None, maker=None):
        built.append(searcher.index)
        raise Stop
    monkeypatch.setattr("vehicle_search.search._load_embedder", lambda manifest, checkpoint, device: None)
    monkeypatch.setattr(app, "build", build)
    monkeypatch.setattr(app, "video_maker", lambda index: None)
    (tmp_path / "ft.pt").write_bytes(b"")

    def run(path, prior):
        with pytest.raises(Stop):
            app.main(["--index", path, "--checkpoint", str(tmp_path / "ft.pt"), "--time-prior", prior])
        return built[-1]
    return run


def test_main_relinks_before_the_app_is_built(tmp_path, tables, run_main, capsys):
    tables("range_s04.json")
    idx = make_linked(tmp_path / "linked")
    off = run_main(idx.path, "off")
    assert off.manifest["linking"]["gate"]["name"] == "none" and off.groups.tolist() == GROUPS
    assert run_main(idx.path, "range").manifest["linking"]["gate"]["name"] == "range"
    assert "time prior: re-linked 9 sightings with components at 0.5" in capsys.readouterr().err


def test_log_names_the_stored_gate_only(tmp_path, tables, run_main, capsys):
    """A stored linking with a range gate is logged by its name, not its table; max_gap with its seconds."""
    tables("range_s04.json")
    idx = make_linked(tmp_path / "linked")
    link.write_linking(idx.path, np.array(GROUPS), "components", 0.5, gate=link.RangeGate(TABLE))
    run_main(idx.path, "range")
    err = capsys.readouterr().err
    assert "(stored linking: gate range, 5 groups)" in err and "window_seconds" not in err and "ranges" not in err
    link.write_linking(idx.path, np.array(GROUPS), "components", 0.5, gate=link.MaxGapGate(60))
    run_main(idx.path, "range")
    assert "(stored linking: gate max_gap 60 s, 5 groups)" in capsys.readouterr().err


def test_refused_without_a_table_or_a_linking(tmp_path, tables, capsys):
    tables("range_s04.json", apply_to=["S05"])  # the synthetic index also holds S02
    idx = make_linked(tmp_path / "linked")
    with pytest.raises(ValueError, match="no camera-pair travel-time prior table applies to scenario S02 "
                                         r"\(tables exist for S05\); start the demo with --time-prior off"):
        app.apply_time_prior(idx, "range")
    assert idx.groups.tolist() == GROUPS
    (tmp_path / "ft.pt").write_bytes(b"")
    ap, args = app.parse_args(["--index", idx.path, "--checkpoint", str(tmp_path / "ft.pt"), "--time-prior", "range"])
    with pytest.raises(SystemExit):
        app.load_searcher(ap, args)  # refused before the model is loaded
    assert "--time-prior range: no camera-pair travel-time prior table applies to scenario S02" in capsys.readouterr().err
    with pytest.raises(ValueError, match="holds no linking"):
        app.apply_time_prior(make_index(tmp_path / "plain"), "range")
