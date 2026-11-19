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
import hashlib
import json
import os
import platform
import subprocess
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
def crop_box(frame, box):
    """Padded crop of an xywh box, resized to MAX_SIDE (exp4a); None if smaller than 8 px."""
    x, y, w, h = box
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, x - PAD * w)), int(max(0, y - PAD * h))
    x1, y1 = int(min(W, x + w * (1 + PAD))), int(min(H, y + h * (1 + PAD)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = frame[y0:y1, x0:x1]
    s = MAX_SIDE / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return crop


def jpeg_bytes(crop):
    """JPEG q92 bytes, identical to what cv2.imwrite writes for the crop files."""
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def row_keys(index):
    """Identity of every embedding row, in index order: (cam, tid, frame, box)."""
    return [[t["cam"], t["tid"], c["frame"], c["box"]] for t in index["tracklets"] for c in t["crops"]]


def order_hash(keys):
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def git_state():
    """Commit of the checkout and whether this experiment folder has uncommitted changes."""
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    commit = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain", "--", ".")
    return dict(commit=commit or None, dirty=bool(status) if status is not None else None)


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
            for ti, (x, y, w, h) in want[f]:
                crop = crop_box(frame, (x, y, w, h))
                if crop is None:
                    continue
                fn = f"{cam}_{tracklets[ti]['tid']}_{f}.jpg"
                key = (ti, len(tracklets[ti]["crops"]))
                if embedders:
                    jb = jpeg_bytes(crop)
                    for e in embedders:
                        e.add(key, jb)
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
    keys = row_keys(index)
    index["row_order_sha256"] = order_hash(keys)
    for e in embedders or []:
        e.save(os.path.join(out, f"{e.model}.npy"), order, keys)
    with open(index_path, "w") as fh:
        json.dump(index, fh)
    print(f"{name}: {len(tracklets)} tracklets, {sum(len(t['crops']) for t in tracklets)} crops")
    return index


MODELS = {
    # name: (Hugging Face repo, input size, normalization mean/std, revision) — reid_models.py settings.
    # Revisions are the snapshots used for the Mac results (siglip2_b: only snapshot in the Mac cache).
    "siglip2_b": ("google/siglip2-base-patch16-256", 256, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5),
                  "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"),
    "clip_b16": ("openai/clip-vit-base-patch16", 224,
                 (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711),
                 "57c216476eefef5ab752ec549e440a49ae4ae5f3"),
}


def resolve_device(device="auto"):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit(f"ERROR: --device cuda requested but torch {torch.__version__} sees no usable CUDA GPU")
    if device == "mps" and not torch.backends.mps.is_available():
        sys.exit("ERROR: --device mps requested but MPS is not available")
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Embedder:
    """Batch crops (JPEG bytes) through one model; L2-normalized float32 features keyed by (tracklet, crop)."""

    def __init__(self, model, batch=32, device="auto", dtype="float32"):
        import torch
        from transformers import AutoModel

        self.torch, self.model, self.batch = torch, model, batch
        self.repo, self.size, mean, std, self.revision = MODELS[model]
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)
        self.dev = resolve_device(device)
        self.dtype_name = dtype
        self.dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        if self.dev == "cuda" and dtype == "bfloat16" and torch.cuda.get_device_capability(0) < (8, 0):
            sys.exit("ERROR: bfloat16 needs compute capability >= 8.0; use float32 (or float16 for a speed run)")
        if self.dev == "cuda" and dtype == "float32":
            # plain fp32 for comparison with the Mac run: no TF32 in matmuls or convolutions
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        self.net = AutoModel.from_pretrained(self.repo, revision=self.revision).to(self.dev, self.dtype).eval()
        self.keys, self.pending, self.feats, self.n, self.t0 = [], [], {}, 0, time.perf_counter()

    def runtime(self):
        """Device, precision and software description recorded with every embedding file."""
        import transformers
        t = self.torch
        info = dict(device=self.dev, dtype=self.dtype_name, batch=self.batch, revision=self.revision,
                    torch=t.__version__, transformers=transformers.__version__, python=platform.python_version(),
                    platform=f"{platform.system()} {platform.machine()}")
        if self.dev == "cuda":
            info.update(gpu=t.cuda.get_device_name(0), compute_capability=".".join(map(str, t.cuda.get_device_capability(0))),
                        arch_list=t.cuda.get_arch_list(), cuda=t.version.cuda, cudnn=t.backends.cudnn.version(),
                        tf32_matmul=t.backends.cuda.matmul.allow_tf32, tf32_cudnn=t.backends.cudnn.allow_tf32)
        return info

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
            out = self.net.get_image_features(pixel_values=self._tensor(self.pending).to(self.dev, self.dtype))
            if not self.torch.is_tensor(out):  # newer transformers return a ModelOutput
                out = out.pooler_output
            out = self.torch.nn.functional.normalize(out.float(), dim=1).cpu().numpy()
        self.feats.update(zip(self.keys, out))
        self.n += len(self.pending)
        if (self.n // self.batch) % 50 == 1:
            print(f"    {self.model}: {self.n} crops ({self.n / (time.perf_counter() - self.t0):.0f} img/s)",
                  file=sys.stderr, flush=True)
        self.keys, self.pending = [], []

    def save(self, path, order, keys):
        self.flush()
        E = np.stack([self.feats[k] for k in order]).astype(np.float32)
        assert len(E) == len(order) == len(keys) and np.isfinite(E).all()
        np.save(path, E)
        info = dict(model=self.model, repo=self.repo, precision=self.dtype_name, input_size=self.size,
                    n=len(E), dim=E.shape[1], seconds=round(time.perf_counter() - self.t0, 1),
                    crops_saved=os.path.isdir(os.path.join(os.path.dirname(path), "crops")),
                    row_order_sha256=order_hash(keys), git=git_state(), **self.runtime())
        with open(os.path.splitext(path)[0] + ".json", "w") as fh:
            json.dump(info, fh)
        print(f"  {os.path.basename(os.path.dirname(path))}: {self.model} {E.shape} in {info['seconds']}s on {self.dev}")


def embed(name, model, batch=32, device="auto", dtype="float32"):
    """Write cache/<set>/<model>.npy from saved crop files (one L2-normalized row per crop, index order)."""
    out = os.path.join(CACHE, name, f"{model}.npy")
    if os.path.exists(out):
        print(f"{name}: {model} embeddings exist, skipping")
        return
    index = json.load(open(os.path.join(CACHE, name, "index.json")))
    if not index.get("crops_saved", True):
        sys.exit(f"ERROR: {name} was built without crop files; rebuild it with --no-save-crops --models {model}")
    e = Embedder(model, batch, device, dtype)
    order = []
    for ti, t in enumerate(index["tracklets"]):
        for ci, c in enumerate(t["crops"]):
            with open(os.path.join(CACHE, name, "crops", c["file"]), "rb") as fh:
                e.add((ti, ci), fh.read())
            order.append((ti, ci))
    e.save(out, order, row_keys(index))


def verify(name, model, sample=32, max_frame=1000, device="auto", dtype="float32", batch=32, seed=0):
    """Check that embedding rows match the index order.

    1. row count == number of crops in the index; 2. stored row-order hash (if recorded) == hash of the index;
    3. re-embed a random sample of rows on this machine and compare with the stored rows (cosine), plus a
       control that pairs each re-embedded crop with the *next* stored row, which must score clearly lower.
    Crops come from saved files, or are re-cut from the video (rows with frame <= max_frame, to bound decoding).
    """
    root = os.path.join(CACHE, name)
    index = json.load(open(os.path.join(root, "index.json")))
    E = np.load(os.path.join(root, f"{model}.npy"))
    meta_path = os.path.join(root, f"{model}.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    keys = row_keys(index)
    rep = dict(set=name, model=model, rows=len(E), crops_in_index=len(keys), rows_match=len(E) == len(keys))
    h = order_hash(keys)
    rep["row_order_hash_recorded"] = meta.get("row_order_sha256")
    rep["row_order_hash_match"] = None if "row_order_sha256" not in meta else meta["row_order_sha256"] == h
    rows = [(i, k) for i, k in enumerate(keys) if index.get("crops_saved", True) or k[2] <= max_frame]
    pick = sorted(np.random.default_rng(seed).choice(len(rows), min(sample, len(rows)), replace=False).tolist())
    pick = [rows[j] for j in pick]
    jpegs = {}
    if index.get("crops_saved", True):
        files = [c["file"] for t in index["tracklets"] for c in t["crops"]]
        for i, _ in pick:
            jpegs[i] = open(os.path.join(root, "crops", files[i]), "rb").read()
    else:
        spec = SETS[name]
        by_cam = collections.defaultdict(list)
        for i, (cam, tid, frame, box) in pick:
            by_cam[cam].append((frame, i, box))
        for cam, items in by_cam.items():
            want = collections.defaultdict(list)
            for frame, i, box in items:
                want[frame].append((i, box))
            cap = cv2.VideoCapture(os.path.join(cam_dir(spec["scen"], cam), "vdo.avi"))
            f, last = 0, max(want)
            while f < last:
                ok, frame_img = cap.read()
                f += 1
                if not ok:
                    sys.exit(f"ERROR: {cam} video ended at frame {f - 1}")
                for i, box in want.get(f, []):
                    jpegs[i] = jpeg_bytes(crop_box(frame_img, box))
            cap.release()
    e = Embedder(model, batch, device, dtype)
    for i, _ in pick:
        e.add(i, jpegs[i])
    e.flush()
    idx = [i for i, _ in pick]
    new = np.stack([e.feats[i] for i in idx])
    cos = (new * E[idx]).sum(1)
    shifted = (new * E[[(i + 1) % len(E) for i in idx]]).sum(1)
    rep.update(sampled_rows=len(idx), sample_source="crop files" if index.get("crops_saved", True)
               else f"re-cut from video (frames <= {max_frame})",
               cosine_same_row_min=round(float(cos.min()), 6), cosine_same_row_mean=round(float(cos.mean()), 6),
               cosine_next_row_max=round(float(shifted.max()), 6), cosine_next_row_mean=round(float(shifted.mean()), 6),
               stored_runtime={k: meta.get(k) for k in ("device", "precision", "batch", "revision")},
               this_runtime=e.runtime())
    rep["order_ok"] = bool(rep["rows_match"] and rep["row_order_hash_match"] is not False
                           and cos.min() > 0.999 and cos.min() > shifted.max())
    return rep


def compare(name, model, dir_a, dir_b):
    """Compare two caches of the same set (e.g. Mac vs CUDA): index identity and per-row embedding agreement."""
    ia = json.load(open(os.path.join(dir_a, name, "index.json")))
    ib = json.load(open(os.path.join(dir_b, name, "index.json")))
    ka, kb = row_keys(ia), row_keys(ib)
    Ea, Eb = np.load(os.path.join(dir_a, name, f"{model}.npy")), np.load(os.path.join(dir_b, name, f"{model}.npy"))
    rep = dict(set=name, model=model, a=dir_a, b=dir_b, index_rows_identical=ka == kb, rows=[len(Ea), len(Eb)])
    if ka == kb and len(Ea) == len(Eb):
        cos = (Ea * Eb).sum(1)
        rep.update(cosine_min=round(float(cos.min()), 6), cosine_p01=round(float(np.percentile(cos, 1)), 6),
                   cosine_mean=round(float(cos.mean()), 6), max_abs_diff=float(np.abs(Ea - Eb).max()),
                   bitwise_equal=bool(np.array_equal(Ea, Eb)))
    for side, d in (("a", dir_a), ("b", dir_b)):
        p = os.path.join(d, name, f"{model}.json")
        rep[f"runtime_{side}"] = json.load(open(p)) if os.path.exists(p) else None
    return rep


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
    b.add_argument("--cache-dir", default=None, help="cache root (default: cache/); use a separate root per device")
    for sp in (b,):
        sp.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
        sp.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                        help="float32 matches the Mac results; float16/bfloat16 only for separate speed runs")
        sp.add_argument("--batch", type=int, default=32, help="embedding batch size (Mac results: 32)")
    v = sub.add_parser("verify", help="check that embedding rows follow the index order (re-embeds a sample)")
    v.add_argument("--set", required=True, choices=sorted(SETS))
    v.add_argument("--model", required=True, choices=sorted(MODELS))
    v.add_argument("--cache-dir", default=None)
    v.add_argument("--sample", type=int, default=32)
    v.add_argument("--max-frame", type=int, default=1000, help="when crops were not saved, sample rows up to this frame")
    v.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    v.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    v.add_argument("--batch", type=int, default=32)
    c = sub.add_parser("compare", help="compare two caches of the same set (index rows and embeddings)")
    c.add_argument("--set", required=True, choices=sorted(SETS))
    c.add_argument("--model", required=True, choices=sorted(MODELS))
    c.add_argument("--a", required=True, help="first cache root, e.g. cache")
    c.add_argument("--b", required=True, help="second cache root, e.g. cache_cuda/fp32_b32")
    args = ap.parse_args()
    if args.cmd == "check":
        rep = check_time(args.scen)
        for scen, tt in rep["travel_time"].items():
            print(scen, json.dumps(tt))
        cams_ = rep["cameras"]
        print(f"{len(cams_)} cameras checked; FPS values {sorted({c['fps_video'] for c in cams_.values()})}")
        print("problems:", rep["problems"] or "none")
        sys.exit(1 if rep["problems"] else 0)
    if args.cmd == "compare":
        print(json.dumps(compare(args.set, args.model, args.a, args.b), indent=1))
        return
    global CACHE
    if args.cache_dir:
        CACHE = os.path.abspath(args.cache_dir)
    if args.cmd == "verify":
        rep = verify(args.set, args.model, args.sample, args.max_frame, args.device, args.dtype, args.batch)
        print(json.dumps(rep, indent=1))
        sys.exit(0 if rep["order_ok"] else 1)
    if args.no_save_crops:
        if not args.models:
            sys.exit("ERROR: --no-save-crops needs at least one model")
        build_index(args.set, [Embedder(m, args.batch, args.device, args.dtype) for m in args.models])
        return
    build_index(args.set)
    for m in args.models:
        embed(args.set, m, args.batch, args.device, args.dtype)


if __name__ == "__main__":
    main()
