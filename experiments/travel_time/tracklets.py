"""Section 9.3.6 inputs: synchronized time, tracklets, crops and Re-ID embeddings.

Subcommands
  check   Verify the time base used by every experiment: video FPS and frame count (OpenCV)
          against the AIC README / cam_framenum, GT frame range, cam_timestamp offsets, and the
          resulting same-vehicle travel times. Writes nothing; evaluate.py stores the same checks.
  build   Build one tracklet set (GT or predicted), sample crops, and embed them with one or
          more models. Everything goes to cache/<set>/ (Git-ignored):
            index.json        tracklets: cam, tid, gid, first/last frame, t0/t1, crop list
            crops/*.jpg       up to K crops per tracklet (max side 320 px)
            <model>.npy       one L2-normalized embedding per crop, in index order

Tracklet sets
  S04_gt            all S04 GT tracklets (time-prior training data; also used to tune the KDE weight)
  S05_gt            all S05 GT tracklets (19 cameras, all frames)
  S05_gt_f1000      S05 GT on the 6 cameras of Section 9.3.2, frames 1-1000
  S05_botsort_f1000 BoT-SORT tracklets from Section 9.3.2 on the same 6 cameras / 1000 frames,
                    filtered and labelled with GT ids as in exp5a_filter_map.py

Method source: exp4a_extract_crops.py, exp4b_embed.py, exp5a_filter_map.py, common.py and
reid_models.py at commit f38b08f (branch poc/sam-and-yolo-pipeline).

Usage:
  uv run python tracklets.py check
  uv run python tracklets.py build --set S05_gt --models siglip2_b clip_b16
"""

import argparse
import collections
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CITYFLOW_DATASET",
                      os.path.join(HERE, "..", "..", "dataset", "AICity22_Track1_MTMC_Tracking"))
CACHE = os.path.join(HERE, "cache")
# Section 9.3.2 inputs (Git-ignored caches of experiments/tracker_comparison).
TRACKER_CACHE = os.environ.get("TRACKER_CACHE", os.path.join(HERE, "..", "tracker_comparison", "cache"))

SPLIT_OF = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation",
            "S06": "test"}
SUBSET_CAMS = ["c010", "c016", "c020", "c025", "c029", "c033"]  # Section 9.3.2 S05 subset
SETS = {
    "S04_gt": dict(scen="S04", source="gt", cams=None, max_frame=None),
    "S05_gt": dict(scen="S05", source="gt", cams=None, max_frame=None),
    "S05_gt_f1000": dict(scen="S05", source="gt", cams=SUBSET_CAMS, max_frame=1000),
    "S05_botsort_f1000": dict(scen="S05", source="botsort", cams=SUBSET_CAMS, max_frame=1000),
}

K_CROPS = 10      # crops per tracklet, sampled uniformly over its lifetime (exp4a)
PAD = 0.05        # context padding around the box (exp4a)
MAX_SIDE = 320    # crop resize limit (exp4a)


# ── dataset and synchronized time ───────────────────────────────────────────
def cam_dir(scen, cam):
    return os.path.join(DATA, SPLIT_OF[scen], scen, cam)


def cams(scen):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, SPLIT_OF[scen], scen, "c*")))


def load_gt(scen, cam):
    """GT rows [frame (1-based), id, x, y, w, h]; only vehicles seen by >= 2 cameras are annotated."""
    a = np.loadtxt(os.path.join(cam_dir(scen, cam), "gt", "gt.txt"), delimiter=",", ndmin=2)
    return a[:, :6].astype(np.float64)


def _kv(path):
    d = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            d[p[0]] = float(p[1])
    return d


def cam_offset(scen, cam):
    """Start time (s) of the camera's video from cam_timestamp/<scen>.txt."""
    return _kv(os.path.join(DATA, "cam_timestamp", f"{scen}.txt"))[cam]


def cam_fps(scen, cam):
    """AIC README: all videos are 10 FPS except S03/c015 (8 FPS). Checked against OpenCV by `check`."""
    return 8.0 if (scen, cam) == ("S03", "c015") else 10.0


def global_time(scen, cam, frame):
    """Synchronized time (s) of a 1-based frame index (common.py::global_time)."""
    return cam_offset(scen, cam) + (np.asarray(frame) - 1) / cam_fps(scen, cam)


def gt_tracklet_times(scen, cam_list=None, max_frame=None):
    """One record per (camera, GT id): synchronized first/last time. Used to learn the time priors."""
    out = []
    for c in cam_list or cams(scen):
        g = load_gt(scen, c)
        if max_frame:
            g = g[g[:, 0] <= max_frame]
        for i in np.unique(g[:, 1]):
            f = g[g[:, 1] == i, 0]
            out.append(dict(cam=c, gid=int(i), t0=float(global_time(scen, c, f.min())),
                            t1=float(global_time(scen, c, f.max()))))
    return out


def gap(a, b):
    """Temporal gap (s) between two tracklets; 0 if they overlap in time."""
    return max(0.0, b["t0"] - a["t1"], a["t0"] - b["t1"])


def centre_diff(a, b):
    """Travel time a -> b as the difference of tracklet centre times (s)."""
    return (b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2


# ── time-base check ─────────────────────────────────────────────────────────
def check_time(scens=("S04", "S05")):
    """Return a dict of per-camera checks and travel-time statistics; raise on hard errors."""
    report = {"fps_rule": "10 FPS except S03/c015 at 8 FPS (AIC README)", "cameras": {}, "travel_time": {}}
    problems = []
    for scen in scens:
        framenum = _kv(os.path.join(DATA, "cam_framenum", f"{scen}.txt"))
        for c in cams(scen):
            cap = cv2.VideoCapture(os.path.join(cam_dir(scen, c), "vdo.avi"))
            fps_cv = cap.get(cv2.CAP_PROP_FPS)
            n_cv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            g = load_gt(scen, c)
            rec = dict(offset_s=cam_offset(scen, c), fps_used=cam_fps(scen, c), fps_video=round(fps_cv, 3),
                       frames_video=n_cv, frames_cam_framenum=int(framenum[c]),
                       gt_frames=[int(g[:, 0].min()), int(g[:, 0].max())], gt_ids=int(len(np.unique(g[:, 1]))))
            if abs(fps_cv - rec["fps_used"]) > 0.01:
                problems.append(f"{scen}/{c}: video FPS {fps_cv} != {rec['fps_used']}")
            if n_cv != rec["frames_cam_framenum"]:
                problems.append(f"{scen}/{c}: video frames {n_cv} != cam_framenum {framenum[c]}")
            if rec["gt_frames"][0] < 1 or rec["gt_frames"][1] > n_cv:
                problems.append(f"{scen}/{c}: GT frames {rec['gt_frames']} outside 1..{n_cv}")
            report["cameras"][f"{scen}/{c}"] = rec
        # same-vehicle travel times between cameras
        trk = gt_tracklet_times(scen)
        gaps, diffs, pairs, vehicles = [], [], set(), set()
        for a in trk:
            for b in trk:
                if a["gid"] == b["gid"] and a["cam"] != b["cam"]:
                    gaps.append(gap(a, b))
                    diffs.append(centre_diff(a, b))
                    pairs.add((a["cam"], b["cam"]))
                    vehicles.add(a["gid"])
        gaps, diffs = np.array(gaps), np.array(diffs)
        report["travel_time"][scen] = dict(
            vehicles_multi_cam=len(vehicles), gt_tracklets=len(trk), ordered_camera_pairs=len(pairs),
            same_vehicle_ordered_pairs=int(len(gaps)),
            gap_median_s=round(float(np.median(gaps)), 2), gap_p99_s=round(float(np.percentile(gaps, 99)), 2),
            centre_diff_abs_median_s=round(float(np.median(np.abs(diffs))), 2),
            centre_diff_abs_max_s=round(float(np.abs(diffs).max()), 2),
            antisymmetric=bool(np.allclose(np.sort(diffs), np.sort(-diffs))))
    report["problems"] = problems
    return report


# ── predicted tracklets (Section 9.3.2 BoT-SORT) ────────────────────────────
def load_roi(scen, cam):
    return cv2.imread(os.path.join(cam_dir(scen, cam), "roi.jpg"), cv2.IMREAD_GRAYSCALE) > 127


def iou_matrix(a, b):
    """IoU between xywh boxes a (N,4) and b (M,4) (common.py)."""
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


def predicted_tracks(scen, cam, max_frame, stats, min_len=10, min_move=0.75):
    """Filter BoT-SORT tracks as exp5a (length, ROI, not static) and label them with GT ids.

    Label rule (exp5a): per-frame Hungarian matching at IoU >= 0.3; a tracklet takes its majority GT id
    if that id matched in >= max(3, 50%) of the tracklet's frames inside the GT id's annotated span,
    else -1 (a distractor that is never a correct match).
    Returns (rows [frame, id, x, y, w, h] of kept tracklets, {tid: gid}).
    """
    from scipy.optimize import linear_sum_assignment

    path = os.path.join(TRACKER_CACHE, "tracks", f"{scen}_{cam}_botsort_f{max_frame}_tracks.json")
    if not os.path.exists(path):
        sys.exit(f"ERROR: missing Section 9.3.2 tracks: {path}\n"
                 "Run experiments/tracker_comparison: track.py --scene S05 --save-tracks")
    pred = np.array(json.load(open(path)), float).reshape(-1, 8)[:, :6]
    pred = pred[pred[:, 0] <= max_frame]
    roi = load_roi(scen, cam)
    H, W = roi.shape
    gt = load_gt(scen, cam)
    gt = gt[gt[:, 0] <= max_frame]
    keep = []
    for tid in np.unique(pred[:, 1]):
        t = pred[pred[:, 1] == tid]
        stats["raw"] += 1
        if len(t) < min_len:
            stats["short"] += 1
            continue
        bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
        by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
        if roi[by, bx].mean() < 0.5:
            stats["outside_roi"] += 1
            continue
        c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
        if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
            stats["static"] += 1
            continue
        keep.append(t)
    stats["kept"] += len(keep)
    kept = np.concatenate(keep) if keep else np.zeros((0, 6))
    votes = collections.defaultdict(collections.Counter)
    gt_by_f = collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for f in np.unique(kept[:, 0]).astype(int):
        pf = kept[kept[:, 0] == f]
        gf = np.array(gt_by_f.get(f, []))
        if len(gf) == 0:
            continue
        m = iou_matrix(pf[:, 2:6], gf[:, 2:6])
        r, k = linear_sum_assignment(-m)
        for i, j in zip(r, k):
            if m[i, j] >= 0.3:
                votes[int(pf[i, 1])][int(gf[j, 1])] += 1
    span = {int(i): (gt[gt[:, 1] == i, 0].min(), gt[gt[:, 1] == i, 0].max()) for i in np.unique(gt[:, 1])}
    labels = {}
    for tid in (int(v) for v in np.unique(kept[:, 1])):
        gid, cnt = votes[tid].most_common(1)[0] if votes[tid] else (-1, 0)
        if gid >= 0:
            f = kept[kept[:, 1] == tid, 0]
            inside = int(((f >= span[gid][0]) & (f <= span[gid][1])).sum())
            gid = gid if cnt >= max(3, 0.5 * inside) else -1
        labels[tid] = gid
        stats["labelled_gt" if gid >= 0 else "unlabelled"] += 1
    stats["gt_tracklets"] += len(span)
    stats["gt_tracklets_covered"] += len({g for g in labels.values() if g >= 0})
    return kept, labels


# ── build: tracklets -> crops -> embeddings ─────────────────────────────────
def sample_rows(rows, k):
    if len(rows) <= k:
        return rows
    idx = np.linspace(0, len(rows) - 1, k).round().astype(int)
    return rows[idx]


def build_index(name, embedders=None):
    """Create cache/<name>/index.json and crops (skipped if the index already exists).

    With `embedders` (streaming mode), no crop file is written: each crop is JPEG-encoded in memory with
    the same OpenCV call and quality as the file path, decoded by PIL from those bytes, and passed to every
    embedder, so the model input equals the file-based path. Embeddings are saved in index order.
    """
    spec = SETS[name]
    scen, out = spec["scen"], os.path.join(CACHE, name)
    index_path = os.path.join(out, "index.json")
    if os.path.exists(index_path):
        if embedders:
            sys.exit(f"ERROR: {index_path} exists; streaming mode builds index and embeddings together")
        print(f"{name}: index exists, skipping crop extraction")
        return json.load(open(index_path))
    os.makedirs(out if embedders else os.path.join(out, "crops"), exist_ok=True)
    tracklets, stats = [], collections.Counter()
    t_start = time.perf_counter()
    for cam in spec["cams"] or cams(scen):
        if spec["source"] == "gt":
            tr = load_gt(scen, cam)
            if spec["max_frame"]:
                tr = tr[tr[:, 0] <= spec["max_frame"]]
            labels = None
        else:
            tr, labels = predicted_tracks(scen, cam, spec["max_frame"], stats)
        want = collections.defaultdict(list)  # frame -> [(tracklet index, box)]
        for tid in (int(v) for v in np.unique(tr[:, 1])):
            rows = tr[tr[:, 1] == tid]
            rows = rows[np.argsort(rows[:, 0])]
            first, last = int(rows[0, 0]), int(rows[-1, 0])
            rec = dict(cam=cam, tid=tid, gid=tid if labels is None else int(labels[tid]),
                       first=first, last=last, n=int(len(rows)),
                       t0=float(global_time(scen, cam, first)), t1=float(global_time(scen, cam, last)), crops=[])
            tracklets.append(rec)
            for r in sample_rows(rows, K_CROPS):
                want[int(r[0])].append((len(tracklets) - 1, r[2:6]))
        if not want:
            continue
        cap = cv2.VideoCapture(os.path.join(cam_dir(scen, cam), "vdo.avi"))
        f, last = 0, max(want)
        while f < last:
            ok, frame = cap.read()
            f += 1
            if not ok:
                sys.exit(f"ERROR: {scen}/{cam} video ended at frame {f - 1} before {last}")
            if f not in want:
                continue
            H, W = frame.shape[:2]
            for ti, (x, y, w, h) in want[f]:
                x0, y0 = int(max(0, x - PAD * w)), int(max(0, y - PAD * h))
                x1, y1 = int(min(W, x + w * (1 + PAD))), int(min(H, y + h * (1 + PAD)))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                crop = frame[y0:y1, x0:x1]
                s = MAX_SIDE / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)),
                                      interpolation=cv2.INTER_AREA)
                fn = f"{cam}_{tracklets[ti]['tid']}_{f}.jpg"
                key = (ti, len(tracklets[ti]["crops"]))
                if embedders:
                    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    for e in embedders:
                        e.add(key, buf.tobytes())
                    fn = None
                else:
                    cv2.imwrite(os.path.join(out, "crops", fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                tracklets[ti]["crops"].append(dict(frame=f, box=[float(v) for v in (x, y, w, h)], file=fn))
        cap.release()
        n_cam = sum(len(t["crops"]) for t in tracklets if t["cam"] == cam)
        print(f"  {name} {cam}: {sum(t['cam'] == cam for t in tracklets)} tracklets, {n_cam} crops "
              f"({time.perf_counter() - t_start:.0f}s)", flush=True)
    order = [(ti, ci) for ti, t in enumerate(tracklets) for ci in range(len(t["crops"]))]
    dropped = [t for t in tracklets if not t["crops"]]
    tracklets = [t for t in tracklets if t["crops"]]
    index = dict(set=name, **spec, k_crops=K_CROPS, tracklets=tracklets, crops_saved=not embedders,
                 dropped_no_crop=len(dropped), predicted_filter=dict(stats) if stats else None)
    for e in embedders or []:
        e.save(os.path.join(out, f"{e.model}.npy"), order)
    with open(index_path, "w") as fh:
        json.dump(index, fh)
    print(f"{name}: {len(tracklets)} tracklets, {sum(len(t['crops']) for t in tracklets)} crops")
    return index


MODELS = {
    # name: (Hugging Face repo, input size, normalization mean/std) — reid_models.py settings
    "siglip2_b": ("google/siglip2-base-patch16-256", 256, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "clip_b16": ("openai/clip-vit-base-patch16", 224,
                 (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


class Embedder:
    """Batch crops (JPEG bytes) through one model; L2-normalized float32 features keyed by (tracklet, crop)."""

    def __init__(self, model, batch=32):
        import torch
        from transformers import AutoModel

        self.torch, self.model, self.batch = torch, model, batch
        self.repo, self.size, mean, std = MODELS[model]
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.net = AutoModel.from_pretrained(self.repo).to(self.dev).eval()
        self.keys, self.pending, self.feats, self.n, self.t0 = [], [], {}, 0, time.perf_counter()

    def _tensor(self, jpegs):
        # square resize (bicubic) + normalization, as reid_models.to_tensor
        from io import BytesIO
        from PIL import Image

        arr = np.stack([np.asarray(Image.open(BytesIO(b)).convert("RGB").resize((self.size, self.size),
                                                                                Image.BICUBIC), np.float32) / 255.0
                        for b in jpegs])
        return self.torch.from_numpy(((arr - self.mean) / self.std).transpose(0, 3, 1, 2).copy())

    def add(self, key, jpeg_bytes):
        self.keys.append(key)
        self.pending.append(jpeg_bytes)
        if len(self.pending) >= self.batch:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        with self.torch.inference_mode():
            out = self.net.get_image_features(pixel_values=self._tensor(self.pending).to(self.dev))
            if not self.torch.is_tensor(out):  # newer transformers return a ModelOutput
                out = out.pooler_output
            out = self.torch.nn.functional.normalize(out.float(), dim=1).cpu().numpy()
        self.feats.update(zip(self.keys, out))
        self.n += len(self.pending)
        if (self.n // self.batch) % 50 == 1:
            print(f"    {self.model}: {self.n} crops ({self.n / (time.perf_counter() - self.t0):.0f} img/s)", flush=True)
        self.keys, self.pending = [], []

    def save(self, path, order):
        self.flush()
        E = np.stack([self.feats[k] for k in order]).astype(np.float32)
        assert len(E) == len(order) and np.isfinite(E).all()
        np.save(path, E)
        info = dict(model=self.model, repo=self.repo, device=self.dev, precision="float32", input_size=self.size,
                    n=len(E), dim=E.shape[1], seconds=round(time.perf_counter() - self.t0, 1),
                    crops_saved=os.path.isdir(os.path.join(os.path.dirname(path), "crops")))
        with open(os.path.splitext(path)[0] + ".json", "w") as fh:
            json.dump(info, fh)
        print(f"  {os.path.basename(os.path.dirname(path))}: {self.model} {E.shape} in {info['seconds']}s on {self.dev}")


def embed(name, model, batch=32):
    """Write cache/<set>/<model>.npy from saved crop files (one L2-normalized row per crop, index order)."""
    out = os.path.join(CACHE, name, f"{model}.npy")
    if os.path.exists(out):
        print(f"{name}: {model} embeddings exist, skipping")
        return
    index = json.load(open(os.path.join(CACHE, name, "index.json")))
    if not index.get("crops_saved", True):
        sys.exit(f"ERROR: {name} was built without crop files; rebuild it with --no-save-crops --models {model}")
    e = Embedder(model, batch)
    order = []
    for ti, t in enumerate(index["tracklets"]):
        for ci, c in enumerate(t["crops"]):
            with open(os.path.join(CACHE, name, "crops", c["file"]), "rb") as fh:
                e.add((ti, ci), fh.read())
            order.append((ti, ci))
    e.save(out, order)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="verify FPS, frame counts, offsets and travel times")
    ck.add_argument("--scen", nargs="+", default=["S04", "S05"])
    b = sub.add_parser("build", help="build tracklets, crops and embeddings for one set")
    b.add_argument("--set", required=True, choices=sorted(SETS))
    b.add_argument("--models", nargs="*", default=sorted(MODELS), choices=sorted(MODELS))
    b.add_argument("--no-save-crops", action="store_true",
                   help="stream crops from the video straight into the models; store only index + embeddings")
    b.add_argument("--cache-dir", default=None, help="cache root (default: cache/); used for verification runs")
    args = ap.parse_args()
    if args.cmd == "check":
        rep = check_time(args.scen)
        for scen, tt in rep["travel_time"].items():
            print(scen, json.dumps(tt))
        cams_ = rep["cameras"]
        print(f"{len(cams_)} cameras checked; FPS values {sorted({c['fps_video'] for c in cams_.values()})}")
        print("problems:", rep["problems"] or "none")
        sys.exit(1 if rep["problems"] else 0)
    global CACHE
    if args.cache_dir:
        CACHE = os.path.abspath(args.cache_dir)
    if args.no_save_crops:
        if not args.models:
            sys.exit("ERROR: --no-save-crops needs at least one model")
        build_index(args.set, [Embedder(m) for m in args.models])
        return
    build_index(args.set)
    for m in args.models:
        embed(args.set, m)


if __name__ == "__main__":
    main()
