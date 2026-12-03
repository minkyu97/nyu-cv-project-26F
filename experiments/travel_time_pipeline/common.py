"""Shared definitions: the sighting sets, the build configuration of main's final pipeline, paths and JSON output.

Pipeline (experiments/detector_tracker_search, #11): YOLO26x -> class-agnostic NMS at IoU 0.40 -> BoT-SORT -> the
vehicle_search tracklet filter -> up to 30 evenly spaced candidate crops (5 % margin, longest side 512 px) -> the 10
largest of them, area-weighted mean. Embedders: the public siglip2_b_256 (bridge) and the fine-tuned SigLIP2-B/16-384
of #11 (checkpoint SHA-256 below, passed with --checkpoint or VS_CHECKPOINT).
"""
import json
import os

EXP = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(EXP, "cache")
VS_CACHE = os.path.join(CACHE, "vs")          # vehicle_search stage caches (detections ... embeddings)
INDEXES = os.path.join(CACHE, "indexes")      # vehicle_search indexes of the predicted sets
GT_CACHE = os.path.join(CACHE, "gt")          # GT-tracklet candidate crops and embeddings
TT_CACHE = os.path.join(CACHE, "tt")          # exported inputs in the cache format of experiments/travel_time
OUT = os.path.join(EXP, "results")
TRAVEL_TIME = os.path.normpath(os.path.join(EXP, "..", "travel_time"))
PR7_RESULTS = os.path.join(TRAVEL_TIME, "results", "S05_results.json")  # baseline; read only

NMS_IOU = 0.40
TRACKER = "botsort"
CHECKPOINT_SHA256 = "484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8"
SUBSET_CAMS = ["c010", "c016", "c020", "c025", "c029", "c033"]  # the small scope of PR #7 (Section 9.3.2 subset)
CANDIDATES, MARGIN, MAX_SIDE, K, SELECTION, AGGREGATION = 30, 0.05, 512, 10, "largest", "area"

# predicted sets: vehicle_search indexes of main's pipeline (GT labels by vehicle_search/gt.py)
PIPE_SETS = {
    "S05_pipe": dict(scen="S05", cams=None, frames=None),
    "S05_pipe_f1000": dict(scen="S05", cams=SUBSET_CAMS, frames=(1, 1000)),
}
# GT sets: GT tracklets of PR #7 (all GT boxes of one vehicle in one camera), cropped with vehicle_search's crop code
GT_SETS = {
    "S04_gt": dict(scen="S04", cams=None, max_frame=None),
    "S05_gt": dict(scen="S05", cams=None, max_frame=None),
    "S05_gt_f1000": dict(scen="S05", cams=SUBSET_CAMS, max_frame=1000),
}
EMBEDDERS = ("siglip2_b_256", "finetuned")
TT_MODEL = {"siglip2_b_256": "vs_siglip2_b_256", "finetuned": "vs_finetuned"}  # model names in the exported cache


def checkpoint_path(arg=None):
    path = arg or os.environ.get("VS_CHECKPOINT")
    if not path:
        raise SystemExit("pass the fine-tuned checkpoint with --checkpoint or the environment variable VS_CHECKPOINT")
    if not os.path.isfile(path):
        raise SystemExit(f"checkpoint {path} not found")
    return os.path.abspath(path)


def build_config(embedder, checkpoint=None):
    """configs/default.toml of vehicle_search with main's final detector / NMS / tracker, the embedder and the cache."""
    from vehicle_search import config

    emb = {"name": embedder} if embedder != "finetuned" else {"name": "finetuned", "checkpoint": checkpoint}
    over = {"paths": {"cache": VS_CACHE}, "detector": {"name": "yolo26x"}, "nms": {"enabled": True, "iou": NMS_IOU},
            "tracker": {"name": TRACKER}, "embedder": emb,
            "crops": {"candidates": CANDIDATES, "margin": MARGIN, "max_side": MAX_SIDE},
            "selection": {"method": SELECTION, "k": K, "aggregation": AGGREGATION}}
    return config.load_config(os.path.join(config.PROJECT, "configs", "default.toml"), overrides=over)


def index_dir(name, embedder):
    return os.path.join(INDEXES, f"{name}_{embedder}")


def save_json(obj, path, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")
    os.replace(tmp, path)
    return path


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None
