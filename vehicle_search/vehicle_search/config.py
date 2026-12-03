"""Build configuration: TOML file merged over the defaults, with unknown sections and keys rejected.

The detector and embedder sections hold the settings of the selected component; settings not given take that component's
defaults (detect.DETECTORS, embedders.EMBEDDERS). Relative paths are resolved against the vehicle_search project
directory.
"""
import copy
import math
import os
import tomllib

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the vehicle_search uv project

DEFAULTS = {
    "paths": {"dataset": "../dataset/AICity22_Track1_MTMC_Tracking", "cache": "cache"},
    "detector": {"name": "yolo26x"},
    "nms": {"enabled": True, "iou": 0.4},  # chosen by experiments/detector_tracker_search
    "tracker": {"name": "botsort", "overrides": {}},
    "filter": {"min_frames": 10, "min_roi_share": 0.5, "min_move": 0.75},
    "crops": {"candidates": 30, "margin": 0.05, "max_side": 512},
    "selection": {"method": "largest", "k": 10, "aggregation": "area"},
    "embedder": {"name": "siglip2_b_256"},
    "matching": {"method": "cosine", "params": {}, "threshold": None},  # written into the manifest (index.py)
    "run": {"workers": 8},
}
OPEN_SECTIONS = ("detector", "embedder")  # keys checked against the selected component's defaults
OPEN_TABLES = ("tracker.overrides", "matching.params")  # keys checked against the tracker's YAML / the matching method
SELECTIONS = ("largest", "uniform")
AGGREGATIONS = ("area", "mean")


def merge(base, override, where=""):
    if where == "matching" and "method" in override:  # a layer that names the method also gives its parameters
        base = {**base, "params": {}}
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key not in base and where not in OPEN_SECTIONS and where not in OPEN_TABLES:
            raise ValueError(f"unknown config key: {where + '.' if where else ''}{key}")
        if isinstance(base.get(key), dict) and not isinstance(value, dict):
            raise ValueError(f"config key {where + '.' if where else ''}{key} must be a table, got {value!r}")
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = merge(base[key], value, f"{where + '.' if where else ''}{key}")
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=None, overrides=None):
    """Defaults <- TOML file <- overrides (nested dict), validated."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "rb") as f:
            cfg = merge(cfg, tomllib.load(f))
    if overrides:
        cfg = merge(cfg, overrides)
    validate(cfg)
    return cfg


INTEGERS = (("selection", "k", 1), ("crops", "candidates", 1), ("crops", "max_side", 8), ("filter", "min_frames", 1),
            ("run", "workers", 1))  # (section, key, minimum)
NUMBERS = (("crops", "margin"), ("filter", "min_roi_share"), ("filter", "min_move"), ("nms", "iou"))
STRINGS = (("paths", "dataset"), ("paths", "cache"), ("tracker", "name"))


def validate(cfg):
    for sec in DEFAULTS:
        if not isinstance(cfg.get(sec), dict):
            raise ValueError(f"config section [{sec}] must be a table")
    for sec, key, low in INTEGERS:
        v = cfg[sec][key]
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"{sec}.{key} must be an integer, got {v!r}")
        if v < low:
            raise ValueError(f"{sec}.{key} must be at least {low}, got {v}")
    for sec, key in NUMBERS:
        v = cfg[sec][key]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{sec}.{key} must be a finite number, got {v!r}")
    for sec, key in STRINGS:
        if not isinstance(cfg[sec][key], str):
            raise ValueError(f"{sec}.{key} must be a string, got {cfg[sec][key]!r}")
    if not isinstance(cfg["nms"]["enabled"], bool):
        raise ValueError(f"nms.enabled must be true or false, got {cfg['nms']['enabled']!r}")
    sel, crops, flt = cfg["selection"], cfg["crops"], cfg["filter"]
    if sel["method"] not in SELECTIONS:
        raise ValueError(f"selection.method must be one of {SELECTIONS}, got {sel['method']!r}")
    if sel["aggregation"] not in AGGREGATIONS:
        raise ValueError(f"selection.aggregation must be one of {AGGREGATIONS}, got {sel['aggregation']!r}")
    if sel["k"] > crops["candidates"]:
        raise ValueError(f"selection.k must be between 1 and crops.candidates ({crops['candidates']}), got {sel['k']}")
    if crops["margin"] < 0:
        raise ValueError(f"crops.margin must not be negative, got {crops['margin']}")
    if not 0 <= flt["min_roi_share"] <= 1:
        raise ValueError(f"filter.min_roi_share must be in [0, 1], got {flt['min_roi_share']}")
    if flt["min_move"] < 0:
        raise ValueError(f"filter.min_move must not be negative, got {flt['min_move']}")
    if cfg["nms"]["enabled"] and not 0 < cfg["nms"]["iou"] <= 1:
        raise ValueError(f"nms.iou must be in (0, 1], got {cfg['nms']['iou']}")
    validate_matching(cfg["matching"])


def validate_matching(m):
    """[matching]: a method that index.load_index() accepts, exactly its parameters, and a threshold in [0, 1] or absent
    (None: no "Not found" cut). The scores of both methods lie in [-1, 1]; the demo's threshold covers [0, 1]."""
    from .index import MATCHING_PARAMS, matching_error

    if not isinstance(m["method"], str) or m["method"] not in MATCHING_PARAMS:
        raise ValueError(f"matching.method must be one of {', '.join(MATCHING_PARAMS)}, got {m['method']!r}")
    names = set(MATCHING_PARAMS[m["method"]])
    if set(m["params"]) != names:
        raise ValueError(f"matching.params of {m['method']} must be exactly {sorted(names) or 'empty'}, got {sorted(m['params'])}")
    err = matching_error(m["method"], m["params"])
    if err:
        raise ValueError(err.replace("matching param ", "matching.params."))
    t = m["threshold"]
    if t is not None and (not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or not 0 <= t <= 1):
        raise ValueError(f"matching.threshold must be a number in [0, 1] (or left out: no cut), got {t!r}")


def project_path(path):
    """Absolute path; relative paths are taken relative to the vehicle_search project directory."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(PROJECT, path))


def component(section, defaults):
    """Settings of the selected component: its defaults updated with the section; unknown keys are rejected."""
    name = section["name"]
    if name not in defaults:
        raise ValueError(f"unknown component {name!r}; available: {', '.join(defaults)}")
    extra = set(section) - set(defaults[name]) - {"name"}
    if extra:
        raise ValueError(f"unknown settings for {name}: {', '.join(sorted(extra))}")
    return {"name": name, **copy.deepcopy(defaults[name]), **{k: v for k, v in section.items() if k != "name"}}


def resolve_device(device):
    """Resolve "auto" to "cuda" if available, else "cpu"."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
