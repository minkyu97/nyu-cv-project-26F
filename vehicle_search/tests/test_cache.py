"""Stage cache keys, atomic writes and config validation."""
import os

import numpy as np
import pytest

from vehicle_search import cache, config


def test_key_depends_on_config_and_upstream_only():
    a = cache.stage_key("tracks", {"tracker": {"name": "botsort", "params": {"track_buffer": 30, "match_thresh": 0.8}}}, "abc")
    b = cache.stage_key("tracks", {"tracker": {"params": {"match_thresh": 0.8, "track_buffer": 30}, "name": "botsort"}}, "abc")
    assert a == b  # independent of the key order
    assert a != cache.stage_key("tracks", {"tracker": {"name": "botsort", "params": {"track_buffer": 60, "match_thresh": 0.8}}}, "abc")
    assert a != cache.stage_key("tracks", {"tracker": {"name": "botsort", "params": {"track_buffer": 30, "match_thresh": 0.8}}}, "abd")
    assert a != cache.stage_key("tracklets", {"tracker": {"name": "botsort", "params": {"track_buffer": 30, "match_thresh": 0.8}}}, "abc")


def test_chain_reuses_upstream(tmp_path):
    """Changing a downstream stage keeps the upstream keys; changing an upstream stage changes every key after it."""
    def chain(det, trk, crops):
        d = cache.Stage(str(tmp_path), "detections", det)
        t = cache.Stage(str(tmp_path), "tracks", trk, d.key)
        c = cache.Stage(str(tmp_path), "crops", crops, t.key)
        return d.key, t.key, c.key
    base = chain({"name": "yolo26x"}, {"name": "botsort"}, {"max_side": 512})
    other_crops = chain({"name": "yolo26x"}, {"name": "botsort"}, {"max_side": 320})
    other_tracker = chain({"name": "yolo26x"}, {"name": "bytetrack"}, {"max_side": 512})
    assert other_crops[:2] == base[:2] and other_crops[2] != base[2]
    assert other_tracker[0] == base[0] and other_tracker[1] != base[1] and other_tracker[2] != base[2]


def test_stage_save_load_atomic(tmp_path):
    s = cache.Stage(str(tmp_path), "tracks", {"name": "botsort"}, "up")
    assert not s.has("S02", "c006")
    s.save("S02", "c006", rows=np.arange(6.0).reshape(2, 3))
    assert s.has("S02", "c006") and s.load("S02", "c006")["rows"].tolist() == [[0, 1, 2], [3, 4, 5]]
    assert sorted(os.listdir(s.dir)) == ["S02_c006.npz", "config.json"]  # no temporary file left
    assert s.path("S02", "c006") == os.path.join(str(tmp_path), "tracks", s.key, "S02_c006.npz")


def test_config_merge_and_validation(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[tracker]\nname = "bytetrack"\n[tracker.overrides]\ntrack_buffer = 60\n[crops]\nmax_side = 320\n')
    cfg = config.load_config(str(p))
    assert cfg["tracker"] == {"name": "bytetrack", "overrides": {"track_buffer": 60}}
    assert cfg["crops"] == {"candidates": 30, "margin": 0.05, "max_side": 320}
    p.write_text("[crops]\nmaxside = 320\n")
    with pytest.raises(ValueError, match="unknown config key: crops.maxside"):
        config.load_config(str(p))
    with pytest.raises(ValueError, match="selection.k"):
        config.load_config(overrides={"selection": {"k": 31}})
    with pytest.raises(ValueError, match="selection.method"):
        config.load_config(overrides={"selection": {"method": "quality"}})



def test_default_config_file_states_the_code_defaults():
    from vehicle_search import detect

    default, code = config.load_config(os.path.join(config.PROJECT, "configs", "default.toml")), config.load_config()
    assert {k: v for k, v in default.items() if k not in config.OPEN_SECTIONS} == {k: v for k, v in code.items() if k not in config.OPEN_SECTIONS}
    assert config.component(default["detector"], detect.DETECTORS) == config.component(code["detector"], detect.DETECTORS)
    assert default["embedder"]["name"] == code["embedder"]["name"]  # embedder defaults: embedders.EMBEDDERS (imports torch)
    # the combination chosen by experiments/detector_tracker_search
    assert default["tracker"] == {"name": "botsort", "overrides": {}}
    assert default["nms"] == {"enabled": True, "iou": 0.4}


def test_component_settings():
    defaults = {"a": {"x": 1, "y": 2}}
    assert config.component({"name": "a", "y": 5}, defaults) == {"name": "a", "x": 1, "y": 5}
    with pytest.raises(ValueError, match="unknown settings for a: z"):
        config.component({"name": "a", "z": 0}, defaults)
    with pytest.raises(ValueError, match="unknown component 'b'"):
        config.component({"name": "b"}, defaults)


@pytest.mark.parametrize("toml, msg", [
    ("crops = 5\n", "config key crops must be a table"),
    ("[tracker]\noverrides = 3\n", "config key tracker.overrides must be a table"),
    ("[selection]\nk = 2.5\n", "selection.k must be an integer"),
    ("[selection]\nk = true\n", "selection.k must be an integer"),
    ('[crops]\ncandidates = "30"\n', "crops.candidates must be an integer"),
    ("[crops]\nmax_side = 4\n", "crops.max_side must be at least 8"),
    ("[crops]\nmax_side = 512.0\n", "crops.max_side must be an integer"),
    ("[filter]\nmin_frames = 0\n", "filter.min_frames must be at least 1"),
    ("[run]\nworkers = 0\n", "run.workers must be at least 1"),
    ('[run]\nworkers = "8"\n', "run.workers must be an integer"),
    ('[crops]\nmargin = "0.05"\n', "crops.margin must be a finite number"),
    ("[filter]\nmin_move = inf\n", "filter.min_move must be a finite number"),
    ("[nms]\niou = nan\n", "nms.iou must be a finite number"),
    ('[nms]\nenabled = "false"\n', "nms.enabled must be true or false"),
    ("[nms]\nenabled = 1\n", "nms.enabled must be true or false"),
    ("[paths]\ndataset = 5\n", "paths.dataset must be a string"),
    ("[paths]\ncache = false\n", "paths.cache must be a string"),
    ("[tracker]\nname = 5\n", "tracker.name must be a string"),
])
def test_config_types(tmp_path, toml, msg):
    p = tmp_path / "c.toml"
    p.write_text(toml)
    with pytest.raises(ValueError, match=msg):
        config.load_config(str(p))


def test_matching_section(tmp_path):
    from vehicle_search import build_index

    assert config.load_config()["matching"] == {"method": "cosine", "params": {}, "threshold": None}
    p = tmp_path / "c.toml"
    p.write_text('[matching]\nmethod = "cosine"\nthreshold = 0.47\n')
    cfg = config.load_config(str(p))
    assert build_index.manifest_matching(cfg) == {"matching": {"method": "cosine", "params": {}}, "threshold": 0.47}
    p.write_text("[matching]\nthreshold = 1\n")  # an integer is taken as a number
    assert build_index.manifest_matching(config.load_config(str(p)))["threshold"] == 1.0
    assert build_index.manifest_matching(config.load_config())["threshold"] is None  # left out: no cut
    p.write_text('[matching]\nmethod = "xcam_dba"\nthreshold = 0.78\n[matching.params]\nk = 3\nalpha = 3\n')
    assert build_index.manifest_matching(config.load_config(str(p))) == {"matching": {"method": "xcam_dba", "params": {"k": 3, "alpha": 3}},
                                                                       "threshold": 0.78}


@pytest.mark.parametrize("toml, msg", [
    ('[matching]\nmethod = "l2"\n', "matching.method must be one of cosine, xcam_dba"),
    ("[matching]\nmethod = 3\n", "matching.method must be one of cosine"),
    ('[matching]\nmethod = "xcam_dba"\n', r"matching.params of xcam_dba must be exactly \['alpha', 'k'\], got \[\]"),
    ('[matching]\nmethod = "xcam_dba"\n[matching.params]\nk = 0\nalpha = 3\n', "matching.params.k of xcam_dba must be an integer >= 1"),
    ('[matching]\nmethod = "xcam_dba"\n[matching.params]\nk = 3\nalpha = "3"\n', "matching.params.alpha of xcam_dba must be a finite number"),
    ('[matching]\nmethod = "xcam_dba"\n[matching.params]\nk = 3\nalpha = 0\n', "matching.params.alpha of xcam_dba must be a finite number > 0"),
    ("[matching.params]\nk = 5\n", r"matching.params of cosine must be exactly empty, got \['k'\]"),
    ("[matching]\nparams = 5\n", "config key matching.params must be a table"),
    ('[matching]\nthreshold = "0.5"\n', r"matching.threshold must be a number in \[0, 1\]"),
    ("[matching]\nthreshold = true\n", r"matching.threshold must be a number in \[0, 1\]"),
    ("[matching]\nthreshold = nan\n", r"matching.threshold must be a number in \[0, 1\]"),
    ("[matching]\nthreshold = inf\n", r"matching.threshold must be a number in \[0, 1\]"),
    ("[matching]\nthreshold = 1.5\n", r"matching.threshold must be a number in \[0, 1\]"),  # the demo accepts [0, 1] only
    ("[matching]\nthreshold = -0.2\n", r"matching.threshold must be a number in \[0, 1\]"),
    ("[matching]\ncut = 0.5\n", "unknown config key: matching.cut"),
])
def test_matching_section_errors(tmp_path, toml, msg):
    p = tmp_path / "c.toml"
    p.write_text(toml)
    with pytest.raises(ValueError, match=msg):
        config.load_config(str(p))


def test_a_layer_that_names_the_matching_method_also_gives_its_parameters(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[matching]\nmethod = "xcam_dba"\nthreshold = 0.78\n[matching.params]\nk = 3\nalpha = 3\n')
    assert config.load_config(str(p))["matching"]["params"] == {"k": 3, "alpha": 3}
    # an override that switches the method drops the parameters of the file
    cfg = config.load_config(str(p), overrides={"matching": {"method": "cosine", "params": {}}})
    assert cfg["matching"] == {"method": "cosine", "params": {}, "threshold": 0.78}
    cfg = config.load_config(str(p), overrides={"matching": {"method": "cosine"}})
    assert cfg["matching"]["params"] == {}
    # an override without a method keeps them, and may change one of them
    assert config.load_config(str(p), overrides={"matching": {"threshold": 0.7}})["matching"]["params"] == {"k": 3, "alpha": 3}
    assert config.load_config(str(p), overrides={"matching": {"params": {"k": 5}}})["matching"]["params"] == {"k": 5, "alpha": 3}
    with pytest.raises(ValueError, match=r"matching.params of xcam_dba must be exactly \['alpha', 'k'\], got \['k'\]"):
        config.load_config(str(p), overrides={"matching": {"method": "xcam_dba", "params": {"k": 5}}})
