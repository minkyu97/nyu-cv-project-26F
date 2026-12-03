"""Section 9.3.2: run trackers on cached detections and score them against CityFlowV2 GT.

Runs every (camera, tracker) pair of a scene on the cached YOLO26x detections
and stores all settings, per-camera metrics and the scene aggregate in one file
per scene, then refreshes the final comparison table:

  results/<SCENE>_results.json   config, detection caches, every run, summary
  results/tracker_comparison.csv one row per (scene, tracker), all scenes

Detection caches are read from cache/dets/yolo26x/<SCENE>_<cam>.npy (written
by detect.py). Per-frame tracks are written to cache/tracks/ with --save-tracks.

Reference: an earlier CUDA FP16 run of the same detector and trackers (scene
values in SOURCE_REFERENCE). This file uses the same tracker adapter (Dets,
make_tracker, track_step), evaluation (iou_matrix, eval_tracks_vs_gt), frame
loop (run_tracker_on_dets) and aggregation (sum of ID switches, unweighted mean
of the other metrics over cameras) as that run, so only the detection caches
differ.

Usage:
  uv run python track.py --check-trackers
  uv run python track.py --scene S02                      # 4 cameras x 5 trackers
  uv run python track.py --scene S05 --save-tracks        # 6 cameras x 5 trackers
  uv run python track.py --scene S05 --cams c029 --trackers fasttrack \\
      --out cache/debug/S05_results.json                  # subset, kept out of results/
  uv run python track.py --summarize                      # rebuild the CSV only
"""

import argparse
import collections
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get("CITYFLOW_DATASET",
                         os.path.join(HERE, "..", "..", "dataset", "AICity22_Track1_MTMC_Tracking"))
DETS_DIR = os.path.join(HERE, "cache", "dets", "yolo26x")
TRACKS_DIR = os.path.join(HERE, "cache", "tracks")
RESULTS_DIR = os.path.join(HERE, "results")
CSV_PATH = os.path.join(RESULTS_DIR, "tracker_comparison.csv")

# The five trackers required by Section 9.3.2, in report order.
# deepocsort is in the source grid but is not in the assignment's required list.
REQUIRED_TRACKERS = ["bytetrack", "botsort", "ocsort", "fasttrack", "tracktrack"]

# Camera subsets and frame ranges of the earlier CUDA FP16 run (SOURCE_REFERENCE).
SCENES = {
    "S02": {"split": "validation", "cameras": ["c006", "c007", "c008", "c009"], "frames": 600},
    "S05": {"split": "validation", "cameras": ["c010", "c016", "c020", "c025", "c029", "c033"],
            "frames": 1000},
    # Full-camera scenes for run_full.sh; no default frame count, so --frames is required.
    "S01": {"split": "train", "cameras": [f"c{i:03d}" for i in range(1, 6)], "frames": None},
    "S03": {"split": "train", "cameras": [f"c{i:03d}" for i in range(10, 16)], "frames": None},
    "S04": {"split": "train", "cameras": [f"c{i:03d}" for i in range(16, 41)], "frames": None},
}

# Scene IDF1 and summed ID switches of an earlier CUDA FP16 run of the same
# detector (YOLO26x, FP16, batch 8) and trackers, rounded to 6 d.p.
SOURCE_REFERENCE = {
    "S02": {"bytetrack": (0.961428, 19), "botsort": (0.983594, 15), "ocsort": (0.960682, 17),
            "fasttrack": (0.97422, 15), "tracktrack": (0.982997, 1)},
    "S05": {"bytetrack": (0.92882, 49), "botsort": (0.946007, 29), "ocsort": (0.935109, 45),
            "fasttrack": (0.945861, 27), "tracktrack": (0.93848, 21)},
}

# Aggregation over the cameras of a scene (source rule: sum "switches", mean the rest).
MEAN_KEYS = ["idf1", "idp", "idr", "recall", "pred_ids_per_gt_track", "dominant_id_coverage",
             "ms_per_frame_this_machine"]
SUM_KEYS = ["num_switches", "gt_tracks"]


# ── tracker adapter ─────────────────────────────────────────────────────────
class Dets:
    """Minimal stand-in for ultralytics Boxes (numpy): trackers read conf, cls,
    xywh and use boolean indexing.
    """

    def __init__(self, tlwh, conf, cls):
        self.tlwh, self.conf, self.cls = tlwh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return Dets(self.tlwh[i], self.conf[i], self.cls[i])

    @property
    def xywh(self):
        return np.c_[self.tlwh[:, :2] + self.tlwh[:, 2:] / 2, self.tlwh[:, 2:]]

    @property
    def xyxy(self):
        return np.c_[self.tlwh[:, :2], self.tlwh[:, :2] + self.tlwh[:, 2:]]


def make_tracker(name="bytetrack"):
    """Instantiate an Ultralytics tracker by name from its built-in YAML config.

    Supported names: bytetrack, botsort, ocsort, deepocsort, fasttrack, tracktrack.
    With img=None in track_step(), global motion compensation is skipped;
    this is correct for static CCTV cameras.
    """
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{name}.yaml")))
    return TRACKER_MAP[cfg.tracker_type](args=cfg)


def track_step(tracker, f, d):
    """One tracker update; d = [x, y, w, h, score, cls] rows ->
    list of [frame, id, x, y, w, h, score, cls].

    img=None disables GMC; correct for static cameras.
    """
    d = np.asarray(d, np.float32).reshape(-1, 6)
    out = np.asarray(tracker.update(Dets(d[:, :4], d[:, 4], d[:, 5]), img=None)).reshape(-1, 8)
    return [[f, tid, x0, y0, x1 - x0, y1 - y0, s, c] for x0, y0, x1, y1, tid, s, c, _ in out]


# ── boxes / evaluation ──────────────────────────────────────────────────────
def iou_matrix(a, b):
    """IoU between xywh boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def eval_tracks_vs_gt(pred, gt, iou_thr=0.3, frames=None):
    """Single-camera tracking quality against the (partial) CityFlow GT.

    pred, gt: arrays [frame, id, x, y, w, h]. Because GT only covers vehicles
    that appear in >=2 cameras, predictions that overlap no GT box (IoU <
    iou_thr) are dropped before computing identity metrics ("GT-masked"), so
    unannotated vehicles are not counted as false positives.
    CityFlowV2 GT boxes are padded (~2x the area of a tight box), so the
    default match threshold is IoU 0.3.
    """
    import motmetrics as mm

    if frames is not None:
        lo, hi = frames
        gt = gt[(gt[:, 0] >= lo) & (gt[:, 0] <= hi)]
        pred = pred[(pred[:, 0] >= lo) & (pred[:, 0] <= hi)]
    acc = mm.MOTAccumulator(auto_id=False)
    gt_by_f = collections.defaultdict(list)
    pr_by_f = collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for r in pred:
        pr_by_f[int(r[0])].append(r)
    n_det_match = 0
    kept_pred = []
    for f in sorted(set(gt_by_f) | set(pr_by_f)):
        g = np.array(gt_by_f.get(f, []), float).reshape(-1, 6)
        p = np.array(pr_by_f.get(f, []), float).reshape(-1, 6)
        if len(p) and len(g):
            ious = iou_matrix(g[:, 2:6], p[:, 2:6])
            p = p[ious.max(0) >= iou_thr]  # GT mask
        elif len(p):
            p = p[:0]
        kept_pred.append(p)
        ious = iou_matrix(g[:, 2:6], p[:, 2:6])
        dist = np.where(ious >= iou_thr, 1 - ious, np.nan)
        acc.update(g[:, 1].astype(int).tolist(), p[:, 1].astype(int).tolist(), dist, frameid=f)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "idp", "idr", "recall", "num_switches", "num_fragmentations",
                                 "mostly_tracked", "num_unique_objects"], name="x")
    res = {k: float(s[k].iloc[0]) for k in s.columns}
    # fragmentation of GT tracklets into predicted ids (via per-frame matches)
    ev = acc.mot_events
    m = ev[ev.Type.isin(["MATCH", "SWITCH"])]
    per_gt = m.groupby("OId")["HId"].nunique()
    res["pred_ids_per_gt_track"] = float(per_gt.mean()) if len(per_gt) else float("nan")
    # majority-id coverage: share of each GT tracklet's frames covered by its dominant predicted id
    cov = []
    gt_len = collections.Counter(gt[:, 1].astype(int))
    for oid, grp in m.groupby("OId"):
        cov.append(grp["HId"].value_counts().iloc[0] / gt_len[int(oid)])
    res["dominant_id_coverage"] = float(np.mean(cov)) if cov else 0.0
    res["gt_tracks"] = int(len(gt_len))
    return res


def load_gt_file(path):
    """Load GT from an explicit gt.txt path.

    Returns float64 array of shape (N, 6): [frame, id, x, y, w, h] (the first six
    comma-separated columns of gt.txt).
    """
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a[:, :6].astype(np.float64)


# ── inputs ──────────────────────────────────────────────────────────────────
def validate_dets(a):
    """Return a list of error strings; empty list means the cache is valid."""
    errs = []
    if a.ndim != 2 or a.shape[1] != 7:
        errs.append(f"expected shape (N, 7) [frame,x,y,w,h,score,coco_cls], got {a.shape}")
        return errs
    frames = a[:, 0]
    if np.any(frames != np.round(frames)):
        errs.append("frame column must contain integers")
    if np.any(frames < 1):
        errs.append(f"frame values must be >= 1 (1-based); min found: {frames.min():.0f}")
    bad_w = int((a[:, 3] <= 0).sum())
    bad_h = int((a[:, 4] <= 0).sum())
    if bad_w:
        errs.append(f"{bad_w} detection(s) have w <= 0")
    if bad_h:
        errs.append(f"{bad_h} detection(s) have h <= 0")
    return errs


def load_dets(dets_dir, scene, cam):
    """Load and validate <dets_dir>/<SCENE>_<cam>.npy; also return its detect.py stats."""
    path = os.path.join(dets_dir, f"{scene}_{cam}.npy")
    if not os.path.exists(path):
        sys.exit(f"ERROR: detection cache not found: {path} (run detect.py first)")
    dets = np.load(path)
    errs = validate_dets(dets)
    if errs:
        sys.exit(f"ERROR: invalid detection cache {path}: " + "; ".join(errs))
    stats_path = os.path.splitext(path)[0] + ".json"
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else None
    info = {"file": rel(path), "rows": int(len(dets)),
            "frame_range": [int(dets[:, 0].min()), int(dets[:, 0].max())] if len(dets) else None,
            "stats": stats}
    return dets, info


def rel(path, start=HERE):
    return os.path.relpath(os.path.abspath(path), start)


def git_state():
    """Commit of the checkout and whether this experiment folder has uncommitted changes."""
    import subprocess

    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    commit = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain", "--", ".")
    return dict(commit=commit or None, dirty=bool(status) if status is not None else None)


def run_environment():
    """Host, code and library versions of this invocation (recorded in result and cache files)."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    def v(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None
    env = dict(host=platform.node(), platform=f"{platform.system()} {platform.machine()}",
               python=platform.python_version(), git=git_state(),
               packages={p: v(p) for p in ("numpy", "torch", "torchvision", "ultralytics", "lap", "motmetrics",
                                           "opencv-python", "opencv-python-headless")},
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return env


def show(path):
    """Path for log messages: relative inside this experiment, absolute outside it."""
    r = rel(path)
    return os.path.abspath(path) if r.startswith("..") else r


# ── tracker run ─────────────────────────────────────────────────────────────
def run_tracker_on_dets(tracker_name, dets, n_frames):
    """Run tracker frame-by-frame on pre-cached detections for frames 1..n_frames.

    Frames with no detections are passed as empty input so the tracker handles
    lost-track timeouts (track_buffer) correctly.

    Returns float64 array of shape (M, 8): [frame, id, x, y, w, h, score, cls].
    """
    tr = make_tracker(tracker_name)
    by_f = collections.defaultdict(list)
    for r in dets:
        by_f[int(r[0])].append(r[1:])  # [x, y, w, h, score, cls]
    rows = []
    for f in range(1, n_frames + 1):
        rows += track_step(tr, f, by_f.get(f, []))
    if not rows:
        return np.zeros((0, 8), float)
    return np.array(rows, float).reshape(-1, 8)


def run_one(scene, cam, tracker, dets_all, gt, gt_path, n_frames, iou_thr, tracks_dir=None, dets_file=None):
    """Run and evaluate one (camera, tracker) pair; return its result record."""
    dets = dets_all[dets_all[:, 0] <= n_frames]
    t0 = time.perf_counter()
    tracks = run_tracker_on_dets(tracker, dets, n_frames)
    elapsed = time.perf_counter() - t0
    ms_per_frame = elapsed / n_frames * 1e3 if n_frames else float("nan")

    pred_for_eval = tracks[:, :6] if len(tracks) else np.zeros((0, 6))
    metrics = eval_tracks_vs_gt(pred_for_eval, gt, iou_thr=iou_thr, frames=(1, n_frames))
    print(f"  {scene}/{cam} {tracker:10s} IDF1 {metrics['idf1']:.4f}  IDsw {metrics['num_switches']:3.0f}  "
          f"IDs/GT {metrics['pred_ids_per_gt_track']:.3f}  {ms_per_frame:.2f} ms/frame", flush=True)

    record = {
        "camera": cam,
        "tracker": tracker,
        "n_frames": n_frames,
        "dets": dets_file or rel(os.path.join(DETS_DIR, f"{scene}_{cam}.npy")),  # cache actually used
        "gt": rel(gt_path, DATASET),
        "iou_thr": iou_thr,
        "n_dets_in_range": int(len(dets)),
        "n_track_rows": int(len(tracks)),
        "wall_time_s": round(elapsed, 4),
        "ms_per_frame_this_machine": round(ms_per_frame, 4),
        **metrics,
    }
    if tracks_dir is not None and len(tracks):
        os.makedirs(tracks_dir, exist_ok=True)
        path = os.path.join(tracks_dir, f"{scene}_{cam}_{tracker}_f{n_frames}_tracks.json")
        with open(path, "w") as f:
            json.dump(tracks.tolist(), f)
    return record


# ── scene results file ──────────────────────────────────────────────────────
def tracker_order(t):
    return REQUIRED_TRACKERS.index(t) if t in REQUIRED_TRACKERS else len(REQUIRED_TRACKERS)


def summarize_runs(scene, runs):
    """Aggregate per-camera runs into one entry per tracker (same rule as the source run)."""
    by_tracker = collections.defaultdict(list)
    for r in runs:
        by_tracker[r["tracker"]].append(r)
    summary = {}
    for tracker in sorted(by_tracker, key=tracker_order):
        items = sorted(by_tracker[tracker], key=lambda r: r["camera"])
        frames = sorted({r["n_frames"] for r in items})
        if len(frames) != 1:
            sys.exit(f"ERROR: {scene}/{tracker} mixes frame counts {frames}")
        means = {k: sum(r[k] for r in items) / len(items) for k in MEAN_KEYS}
        entry = {"num_cameras": len(items), "cameras": [r["camera"] for r in items],
                 "frames_per_camera": frames[0]}
        entry.update({k: round(v, 6) for k, v in means.items()})
        entry.update({k: int(round(sum(r[k] for r in items))) for k in SUM_KEYS})
        ref = SOURCE_REFERENCE.get(scene, {}).get(tracker)
        complete = sorted(entry["cameras"]) == sorted(SCENES.get(scene, {}).get("cameras", []))
        if ref and complete:
            entry["source_idf1"], entry["source_num_switches"] = ref
            entry["delta_idf1"] = round(means["idf1"] - ref[0], 6)
            entry["delta_num_switches"] = entry["num_switches"] - ref[1]
        summary[tracker] = entry
    return summary


def build_scene_results(scene, runs, det_info, description=None):
    runs = sorted(runs, key=lambda r: (r["camera"], tracker_order(r["tracker"])))
    cameras = sorted({r["camera"] for r in runs})
    return {
        "scene": scene,
        "description": description or (f"Section 9.3.2 tracker comparison on CityFlowV2 {scene}: "
                                       "YOLO26x cached detections, 5 Ultralytics trackers"),
        "config": {
            "split": SCENES.get(scene, {}).get("split", "validation"),
            "cameras": cameras,
            "frames": sorted({r["n_frames"] for r in runs}),
            "trackers": sorted({r["tracker"] for r in runs}, key=tracker_order),
            "tracker_params": "Ultralytics built-in <tracker>.yaml defaults (ultralytics==8.4.199)",
            "detector": "yolo26x",
            "iou_thr": sorted({r["iou_thr"] for r in runs}),
            "gt_masked": True,
            "global_motion_compensation": False,
            "frame_range": "1..n_frames; frames without detections are still passed to the tracker",
            "aggregation": ("summary: num_switches and gt_tracks summed over cameras; all other "
                            "metrics are unweighted means over cameras (same rule as the source run)"),
            "source_reference": ("source_idf1 / source_num_switches: an earlier CUDA FP16 run of the same "
                                 "detector and trackers (values in SOURCE_REFERENCE in track.py)"),
            "paths": "dets relative to experiments/tracker_comparison/; gt relative to the dataset root",
        },
        "detection_caches": {cam: det_info[cam] for cam in cameras if cam in det_info},
        "runs": runs,
        "summary": summarize_runs(scene, runs),
    }


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        f.write("\n")
    os.replace(tmp, path)


CSV_FIELDS = ["scene", "tracker", "num_cameras", "cameras", "frames_per_camera",
              "idf1", "idp", "idr", "recall", "num_switches", "pred_ids_per_gt_track",
              "dominant_id_coverage", "gt_tracks", "ms_per_frame_this_machine",
              "source_idf1", "delta_idf1", "source_num_switches", "delta_num_switches"]


def write_comparison_csv(results_dir=RESULTS_DIR, csv_path=CSV_PATH):
    """Rebuild the final table from every results/<SCENE>_results.json."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "S[0-9][0-9]_results.json"))):
        data = json.load(open(path))
        for tracker, entry in data["summary"].items():
            rows.append({"scene": data["scene"], "tracker": tracker, **entry,
                         "cameras": " ".join(entry["cameras"])})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {show(csv_path)} ({len(rows)} rows)")
    return rows


# ── environment check ───────────────────────────────────────────────────────
def check_trackers():
    """Verify all five required trackers are importable and functional."""
    print("Checking tracker availability in ultralytics TRACKER_MAP ...")
    try:
        from ultralytics.trackers.track import TRACKER_MAP
        print(f"  TRACKER_MAP keys: {sorted(TRACKER_MAP.keys())}")
    except ImportError as e:
        print(f"  ERROR: cannot import TRACKER_MAP: {e}")
        return False
    all_ok = True
    for name in REQUIRED_TRACKERS:
        try:
            tr = make_tracker(name)
            print(f"  {name:12s} OK  ({type(tr).__module__}.{type(tr).__name__})")
        except Exception as e:
            print(f"  {name:12s} FAILED — {e}")
            all_ok = False
    return all_ok


# ── main ────────────────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", choices=sorted(SCENES), help="scene to run")
    p.add_argument("--cams", nargs="+", help="cameras to run (default: the scene's camera subset)")
    p.add_argument("--trackers", nargs="+", default=REQUIRED_TRACKERS, choices=REQUIRED_TRACKERS)
    p.add_argument("--frames", type=int, default=None,
                   help="evaluate frames 1..N (default: 600 for S02, 1000 for S05)")
    p.add_argument("--iou-thr", type=float, default=0.3,
                   help="IoU threshold for GT masking and matching (default 0.3; CityFlowV2 GT boxes "
                        "are ~2x the tight vehicle size)")
    p.add_argument("--dets-dir", default=DETS_DIR, help="directory of <SCENE>_<cam>.npy caches")
    p.add_argument("--out", default=None,
                   help="scene results JSON (default: results/<SCENE>_results.json). Runs are merged "
                        "into an existing file.")
    p.add_argument("--overwrite", action="store_true",
                   help="replace runs that already exist in the results file")
    p.add_argument("--save-tracks", action="store_true",
                   help="also write per-frame tracks to cache/tracks/ (Git-ignored)")
    p.add_argument("--summarize", action="store_true",
                   help="only rebuild results/tracker_comparison.csv from the scene files")
    p.add_argument("--check-trackers", action="store_true",
                   help="verify that all required trackers can be built, then exit")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.check_trackers:
        sys.exit(0 if check_trackers() else 1)
    if args.summarize:
        write_comparison_csv()
        return
    if not args.scene:
        parser.error("--scene is required (or use --summarize / --check-trackers)")

    scene, spec = args.scene, SCENES[args.scene]
    cams = args.cams or spec["cameras"]
    n_frames = args.frames or spec["frames"]
    if n_frames is None:
        parser.error(f"--frames is required for {scene}")
    out = args.out or os.path.join(RESULTS_DIR, f"{scene}_results.json")

    existing = json.load(open(out)) if os.path.exists(out) else None
    runs = list(existing["runs"]) if existing else []
    det_info = dict(existing.get("detection_caches", {})) if existing else {}
    if existing and existing["scene"] != scene:
        sys.exit(f"ERROR: {out} holds scene {existing['scene']}, not {scene}")
    # A scene file holds one frame count, one IoU threshold and one detection-cache directory;
    # check before running anything.
    other_frames = sorted({r["n_frames"] for r in runs} - {n_frames})
    if other_frames:
        sys.exit(f"ERROR: {show(out)} holds runs over {other_frames} frames but {n_frames} were requested; "
                 "pass --out to write these runs to a separate file")
    other_iou = sorted({r["iou_thr"] for r in runs} - {args.iou_thr})
    if other_iou:
        sys.exit(f"ERROR: {show(out)} holds runs at --iou-thr {other_iou} but {args.iou_thr} was requested; "
                 "pass --out to write these runs to a separate file")
    other_dets = sorted({os.path.dirname(r["dets"]) for r in runs} - {rel(args.dets_dir)})
    if other_dets:
        sys.exit(f"ERROR: {show(out)} holds runs on caches in {other_dets} but --dets-dir {rel(args.dets_dir)} "
                 "was requested; pass --out to write these runs to a separate file")

    todo = [(c, t) for c in cams for t in args.trackers]
    clash = [(c, t) for c, t in todo
             if any(r["camera"] == c and r["tracker"] == t and r["n_frames"] == n_frames for r in runs)]
    if clash and not args.overwrite:
        sys.exit(f"ERROR: {show(out)} already has {len(clash)} of these runs, e.g. {clash[0]}; "
                 "pass --overwrite to replace them or --out to write elsewhere")

    print(f"{scene}: cameras {' '.join(cams)} | trackers {' '.join(args.trackers)} | "
          f"frames 1-{n_frames} | IoU {args.iou_thr}")
    tracks_dir = TRACKS_DIR if args.save_tracks else None
    for cam in cams:
        dets_all, info = load_dets(args.dets_dir, scene, cam)
        covered = (info["stats"] or {}).get("frames_processed")
        if covered is not None and covered < n_frames:
            sys.exit(f"ERROR: {info['file']} covers frames 1-{covered} but {n_frames} were requested; "
                     f"rerun detect.py with --max-frames {n_frames}")
        det_info[cam] = info
        gt_path = os.path.join(DATASET, spec["split"], scene, cam, "gt", "gt.txt")
        if not os.path.exists(gt_path):
            sys.exit(f"ERROR: GT file not found: {gt_path}")
        gt = load_gt_file(gt_path)
        for tracker in args.trackers:
            rec = run_one(scene, cam, tracker, dets_all, gt, gt_path, n_frames, args.iou_thr, tracks_dir,
                          dets_file=info["file"])
            runs = [r for r in runs
                    if not (r["camera"] == cam and r["tracker"] == tracker and r["n_frames"] == n_frames)]
            runs.append(rec)

    result = build_scene_results(scene, runs, det_info)
    if existing and "notes" in existing:
        result["notes"] = existing["notes"]
    # one entry per track.py invocation that wrote into this file (tracking and evaluation run on the CPU)
    result["invocations"] = (existing.get("invocations", []) if existing else []) + [dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), cameras=cams, trackers=args.trackers, frames=n_frames,
        iou_thr=args.iou_thr, dets_dir=rel(args.dets_dir), **run_environment())]
    write_json(result, out)
    print(f"Wrote {show(out)} ({len(runs)} runs)")
    if os.path.dirname(os.path.abspath(out)) == RESULTS_DIR:
        write_comparison_csv()


if __name__ == "__main__":
    main()
