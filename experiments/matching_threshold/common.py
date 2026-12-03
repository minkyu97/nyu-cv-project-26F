"""Shared definitions: scenarios, the build configuration of the chosen combination, paths and JSON output.

The index configuration is fixed by experiments/detector_tracker_search and the earlier experiments: YOLO26x, class-agnostic
NMS at IoU 0.40 before tracking, BoT-SORT (the defaults of vehicle_search), the default tracklet filter, crops (30
candidates, 5 % margin, longest side 512), the 10 largest crops with an area-weighted mean, and the fine-tuned SigLIP2-B
384 embedder (checkpoint passed with --checkpoint or the environment variable VS_CHECKPOINT, checked against
CHECKPOINT_SHA256).

  S02  selection scenario. Gallery: the index S02_yolo26x_nms040_botsort of experiments/detector_tracker_search, built
       from the stage caches of that experiment; queries: its 450 GT query crops (cache/queries/S02.npz there).
  S05  held out. Its index is built once (build_indexes.py) and evaluated once, after results/selection.json is committed.
"""
import json
import os

EXP = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(EXP, "cache")  # query embeddings, S02 index with the chosen matching (git-ignored)
OUT = os.path.join(EXP, "results")
DTS = os.path.normpath(os.path.join(EXP, "..", "detector_tracker_search"))
DTS_CACHE = os.path.join(DTS, "cache")  # stage caches, S02 indexes and S02 query embeddings of that experiment
S02_GALLERY = os.path.join(DTS_CACHE, "indexes", "S02_yolo26x_nms040_botsort")
S02_QUERIES = os.path.join(DTS_CACHE, "queries", "S02.npz")
CHECKPOINT_SHA256 = "484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8"
NMS_IOU = 0.40
COMBINATION = "yolo26x_nms040_botsort"


def checkpoint_path(arg=None):
    path = arg or os.environ.get("VS_CHECKPOINT")
    if not path:
        raise SystemExit("pass the fine-tuned checkpoint with --checkpoint or the environment variable VS_CHECKPOINT")
    if not os.path.isfile(path):
        raise SystemExit(f"checkpoint {path} not found")
    return os.path.abspath(path)


def build_config(checkpoint, cache=None, matching=None):
    """configs/default.toml of vehicle_search (YOLO26x + NMS 0.40 + BoT-SORT) with the fine-tuned embedder, optionally
    another stage cache directory and a [matching] section (method, params, threshold)."""
    from vehicle_search import config

    over = {"embedder": {"name": "finetuned", "checkpoint": checkpoint}}
    if cache:
        over["paths"] = {"cache": cache}
    if matching is not None:
        over["matching"] = matching
    cfg = config.load_config(os.path.join(config.PROJECT, "configs", "default.toml"), overrides=over)
    assert cfg["detector"]["name"] == "yolo26x" and cfg["tracker"]["name"] == "botsort", cfg
    assert cfg["nms"] == {"enabled": True, "iou": NMS_IOU}, cfg["nms"]
    return cfg


def save_json(obj, fname, indent=1):
    path = os.path.join(OUT, fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)
    return path


def load_json(fname):
    path = os.path.join(OUT, fname)
    return json.load(open(path)) if os.path.exists(path) else None
