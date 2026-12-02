"""Shared definitions: the detector x tracker combinations, the build configuration of each, paths and JSON output.

Combinations (all on S02, every frame of its 4 cameras):
  primary    yolo26x and rtdetrv2_r50, each with class-agnostic NMS at IoU 0.40 before tracking, x bytetrack, botsort,
             fasttrack, tracktrack (8), plus the baseline yolo26x + bytetrack without extra NMS (the combination named
             in the proposal and the default configuration of vehicle_search)
  secondary  the other 7 combinations without extra NMS (never used for the choice)
Everything else is fixed: the fine-tuned SigLIP2-B 384 embedder (checkpoint passed with --checkpoint or the environment
variable VS_CHECKPOINT, checked against CHECKPOINT_SHA256), the default tracklet filter, crops (30 candidates, 5 % margin,
longest side 512) and selection (10 largest boxes, area-weighted mean), cosine similarity.
"""
import json
import os

EXP = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(EXP, "cache")  # stage caches, indexes, query embeddings (git-ignored)
OUT = os.path.join(EXP, "results")
SCENARIO = "S02"
DETECTORS = ("yolo26x", "rtdetrv2_r50")
TRACKERS = ("bytetrack", "botsort", "fasttrack", "tracktrack")
NMS_IOU = 0.40  # class-agnostic NMS before tracking, selected on S02 in experiments/detector_comparison
CHECKPOINT_SHA256 = "484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8"
BASELINE = ("yolo26x", False, "bytetrack")
PRIMARY = tuple((d, True, t) for d in DETECTORS for t in TRACKERS) + (BASELINE,)
SECONDARY = tuple((d, False, t) for d in DETECTORS for t in TRACKERS if (d, False, t) != BASELINE)
ALL = PRIMARY + SECONDARY
DET_LABEL = {"yolo26x": "YOLO26x", "rtdetrv2_r50": "RT-DETRv2-R50"}
TRK_LABEL = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT", "fasttrack": "FastTrack", "tracktrack": "TrackTrack"}


def name(c):
    """('yolo26x', True, 'bytetrack') -> 'yolo26x_nms040_bytetrack'; without NMS 'yolo26x_nonms_bytetrack'."""
    det, nms, trk = c
    return f"{det}_{'nms%03d' % round(NMS_IOU * 100) if nms else 'nonms'}_{trk}"


def parse(n):
    det, nms, trk = n.rsplit("_", 2)
    return det, nms != "nonms", trk


def label(c):
    det, nms, trk = c
    return f"{DET_LABEL[det]} + {TRK_LABEL[trk]}" + ("" if nms else ", no extra NMS")


def index_dir(c):
    return os.path.join(CACHE, "indexes", f"{SCENARIO}_{name(c)}")


def checkpoint_path(arg=None):
    path = arg or os.environ.get("VS_CHECKPOINT")
    if not path:
        raise SystemExit("pass the fine-tuned checkpoint with --checkpoint or the environment variable VS_CHECKPOINT")
    if not os.path.isfile(path):
        raise SystemExit(f"checkpoint {path} not found")
    return os.path.abspath(path)


def build_config(c, checkpoint):
    """Configuration of one combination: configs/default.toml of vehicle_search with the detector, the NMS, the tracker,
    the embedder and the cache directory replaced."""
    from vehicle_search import config

    det, nms, trk = c
    over = {"paths": {"cache": CACHE}, "detector": {"name": det}, "nms": {"enabled": nms, "iou": NMS_IOU if nms else 0.7},
            "tracker": {"name": trk}, "embedder": {"name": "finetuned", "checkpoint": checkpoint}}
    return config.load_config(os.path.join(config.PROJECT, "configs", "default.toml"), overrides=over)


def save_json(obj, fname, indent=1):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, fname)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)
    return path


def load_json(fname):
    path = os.path.join(OUT, fname)
    return json.load(open(path)) if os.path.exists(path) else None
