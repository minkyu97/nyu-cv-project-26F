"""Shared building blocks for the runnable end-to-end architecture scripts (arch_a/b/c/d_*.py).

Sources   : dataset cameras (--scen/--cams: sync offsets, fps and ROI from CityFlowV2) or arbitrary video files
            (--videos with optional --offsets in seconds)
Detection : Ultralytics (YOLO26, RT-DETR) or transformers (D-FINE, RF-DETR) - same backends as alt1_detect_cache.py
Tracking  : Ultralytics trackers (bytetrack, botsort, ocsort, deepocsort, fasttrack, tracktrack) on detections
Re-ID     : reid_models.build (clipreid_pt_c05, siglip2_reid, ft_<tag>, ...), area-weighted tracklet embeddings
Search    : cosine similarity against a cached gallery (.npz), optional camera-pair time prior re-ranking
Output    : results.json + contact sheet (query and top-K sightings) + a time-ordered sighting timeline
"""
import argparse
import collections
import hashlib
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from common import (TRAIN_FOR, cam_fps, cam_offset, cams, gpu_guard, iou_matrix, iter_frames, learn_time_prior, load_roi,
                    time_ok, video_path)

COCO_VEHICLES = {"car": 2, "bus": 5, "truck": 7}
DETECTORS = {"yolo26x": ("ultra", "yolo26x.pt"), "yolo26m": ("ultra", "yolo26m.pt"), "rtdetr-x": ("ultra", "rtdetr-x.pt"),
             "dfine-x": ("hf", "ustc-community/dfine-xlarge-obj2coco"), "rfdetr-b": ("hf", "roboflow/rf-detr-base")}
ROOT = os.path.dirname(os.path.abspath(__file__))


# ── sources ─────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Camera:
    name: str
    path: str
    offset: float  # synchronized start time (s)
    fps: float
    roi: np.ndarray | None
    scen: str | None = None

    def time(self, frame):
        return self.offset + (frame - 1) / self.fps


def add_common_args(ap: argparse.ArgumentParser):
    g = ap.add_argument_group("input")
    g.add_argument("--scen", default="S05", help="CityFlowV2 scenario (ignored if --videos is given)")
    g.add_argument("--cams", nargs="*", default=None, help="cameras of --scen (default: all)")
    g.add_argument("--videos", nargs="*", default=None, help="arbitrary video files, one per camera")
    g.add_argument("--offsets", nargs="*", type=float, default=None, help="start time (s) of each --videos file")
    g.add_argument("--fps", type=float, default=10.0, help="frame rate of --videos")
    g.add_argument("--max-frames", type=int, default=1000, help="frames per camera to index (1 = start of video)")
    g = ap.add_argument_group("query / output")
    g.add_argument("--query", nargs="+", required=True, help="query image(s) of the vehicle (a crop or a photo)")
    g.add_argument("--topk", type=int, default=10)
    g.add_argument("--reid", default="ft_siglip2b_s134",
                   help="Re-ID model (see reid_models.py); default: SigLIP2-B fine-tuned on S01/S03/S04 (weights/ft_siglip2b_s134.pt)")
    g.add_argument("--out", default=os.path.join(ROOT, "results", "arch_demo"))
    g.add_argument("--rebuild", action="store_true", help="ignore the cached gallery")
    g.add_argument("--time-prior", choices=["none", "pair"], default="pair",
                   help="re-rank by the camera-pair travel-time prior after the user confirms a sighting (dataset only)")
    g.add_argument("--confirm", type=int, default=None,
                   help="rank (1-based) of a sighting the user confirms; others are re-ranked by the time prior")
    g.add_argument("--rerank", action="store_true", help="k-reciprocal re-ranking of the result list")
    g.add_argument("--gpu-fraction", type=float, default=0.7)


def cameras_from_args(args) -> list[Camera]:
    if args.videos:
        offs = args.offsets or [0.0] * len(args.videos)
        return [Camera(os.path.splitext(os.path.basename(v))[0] + f"_{i}", v, offs[i], args.fps, None) for i, v in enumerate(args.videos)]
    return [Camera(c, video_path(args.scen, c), cam_offset(args.scen, c), cam_fps(args.scen, c), load_roi(args.scen, c), args.scen)
            for c in (args.cams or cams(args.scen))]


def cache_path(args, kind, extra=""):
    key = json.dumps(dict(kind=kind, scen=args.scen, cams=args.cams, videos=args.videos, max_frames=args.max_frames,
                          reid=args.reid, extra=extra), sort_keys=True)
    os.makedirs(args.out, exist_ok=True)
    return os.path.join(args.out, f"gallery_{kind}_{hashlib.md5(key.encode()).hexdigest()[:10]}.npz")


# ── detection ───────────────────────────────────────────────────────────────────────────────────────────────────
class Detector:
    """detect(list of BGR frames) -> list of arrays [x, y, w, h, score, coco_cls] (car/bus/truck, score >= conf)."""

    def __init__(self, name="yolo26x", imgsz=640, conf=0.1):
        import torch

        self.backend, ref = DETECTORS[name]
        self.imgsz, self.conf, self.torch = imgsz, conf, torch
        if self.backend == "ultra":
            from ultralytics import RTDETR, YOLO

            w = os.path.join(ROOT, "weights", ref)
            self.model = (RTDETR if ref.startswith("rtdetr") else YOLO)(w if os.path.exists(w) else ref)
        else:
            from transformers import AutoModelForObjectDetection, AutoProcessor

            self.proc = AutoProcessor.from_pretrained(ref)
            self.model = AutoModelForObjectDetection.from_pretrained(ref, dtype=torch.float16).cuda().eval()
            self.keep = {i: COCO_VEHICLES[n] for i, n in self.model.config.id2label.items() if n in COCO_VEHICLES}

    def __call__(self, frames):
        if self.backend == "ultra":
            out = []
            for r in self.model.predict(frames, imgsz=self.imgsz, conf=self.conf, classes=list(COCO_VEHICLES.values()), half=True, verbose=False):
                xyxy = r.boxes.xyxy.cpu().numpy()
                out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()])
            return out
        with self.torch.inference_mode():
            inp = self.proc(images=[cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], return_tensors="pt").to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            res = self.proc.post_process_object_detection(self.model(**inp), threshold=self.conf, target_sizes=[f.shape[:2] for f in frames])
        out = []
        for r in res:
            lab = r["labels"].cpu().numpy()
            m = np.array([int(i) in self.keep for i in lab], bool)
            xyxy = r["boxes"].float().cpu().numpy()[m]
            out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r["scores"].float().cpu().numpy()[m],
                             np.array([self.keep.get(int(i), -1) for i in lab])[m]])
        return out


def detect_video(cam: Camera, det: Detector, max_frames, step=1, bs=8):
    """Yield (frame_idx, frame, dets) for every step-th frame (batched inference)."""
    buf = []
    for f, frame in iter_frames(cam.path, 1, max_frames, step=step):
        buf.append((f, frame))
        if len(buf) == bs:
            yield from ((f_, fr, d) for (f_, fr), d in zip(buf, det([b[1] for b in buf])))
            buf = []
    if buf:
        yield from ((f_, fr, d) for (f_, fr), d in zip(buf, det([b[1] for b in buf])))


# ── tracking ────────────────────────────────────────────────────────────────────────────────────────────────────
class Dets:
    """Minimal stand-in for ultralytics Boxes (numpy): trackers read conf, cls, xywh and use boolean indexing."""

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
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(f"{name}.yaml")))
    return TRACKER_MAP[cfg.tracker_type](args=cfg)


def track_step(tracker, f, d):
    """One tracker update; d = [x, y, w, h, score, cls] rows -> list of [frame, id, x, y, w, h, score, cls]."""
    d = np.asarray(d, np.float32).reshape(-1, 6)
    out = np.asarray(tracker.update(Dets(d[:, :4], d[:, 4], d[:, 5]), img=None)).reshape(-1, 8)
    return [[f, tid, x0, y0, x1 - x0, y1 - y0, s, c] for x0, y0, x1, y1, tid, s, c, _ in out]


def filter_tracklets(tracks, roi=None, min_len=10, min_move=0.75):
    """Drop short, static (parked) and outside-ROI tracklets -> {track id: rows}."""
    keep = {}
    for tid in np.unique(tracks[:, 1]) if len(tracks) else []:
        t = tracks[tracks[:, 1] == tid]
        if len(t) < min_len:
            continue
        if roi is not None:
            H, W = roi.shape
            bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
            by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
            if roi[by, bx].mean() < 0.5:
                continue
        c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
        if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
            continue
        keep[int(tid)] = t[np.argsort(t[:, 0])]
    return keep


# ── crops / embeddings / gallery ────────────────────────────────────────────────────────────────────────────────
def crop(frame, box, pad=0.05, max_side=320):
    H, W = frame.shape[:2]
    x, y, w, h = box
    x0, y0 = int(max(0, x - pad * w)), int(max(0, y - pad * h))
    x1, y1 = int(min(W, x + w * (1 + pad))), int(min(H, y + h * (1 + pad)))
    c = frame[y0:y1, x0:x1]
    s = max_side / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return c


def sample_tracklet_crops(cam: Camera, tracklets: dict, k=5):
    """Second pass over the video: k evenly spaced crops per tracklet -> {tid: [(frame, box, BGR crop)]}."""
    want = collections.defaultdict(list)
    for tid, t in tracklets.items():
        rows = t if len(t) <= k else t[np.linspace(0, len(t) - 1, k).round().astype(int)]
        for r in rows:
            want[int(r[0])].append((tid, r[2:6]))
    out = collections.defaultdict(list)
    if want:
        for f, frame in iter_frames(cam.path, 1, max(want)):
            for tid, b in want.get(f, []):
                out[tid].append((f, [float(v) for v in b], crop(frame, b)))
    return out


def embed_bgr(embedder, crops_bgr, bs=64):
    out = []
    for i in range(0, len(crops_bgr), bs):
        out.append(embedder([Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[i:i + bs]]))
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def save_gallery(path, emb, meta, thumbs):
    th = np.stack(thumbs).astype(np.uint8) if thumbs else np.zeros((0, 135, 180, 3), np.uint8)
    np.savez_compressed(path, emb=emb.astype(np.float32), meta=np.array(json.dumps(meta)), thumbs=th)


def load_gallery(path):
    z = np.load(path)
    return z["emb"], json.loads(str(z["meta"])), list(z["thumbs"])


def thumb(c, size=(180, 135)):
    return cv2.resize(c, size)


# ── search / output ─────────────────────────────────────────────────────────────────────────────────────────────
def load_queries(paths):
    imgs = [cv2.imread(p) for p in paths]
    missing = [p for p, im in zip(paths, imgs) if im is None]
    if missing:
        raise SystemExit(f"cannot read query image(s): {missing}")
    return imgs


def search(q_emb, G, meta, topk, prior=None, confirm=None, rerank=False):
    """q_emb: (D,) query embedding (mean of query images). Returns ranked list of (gallery index, score).
    rerank=True applies k-reciprocal re-ranking (k1=10, k2=3, lambda=0.6, the S02-tuned values) to the order."""
    s = G @ q_emb
    if rerank and len(G) > 10:
        from rerank import k_reciprocal

        d = k_reciprocal(q_emb[None].astype(np.float32), G.astype(np.float32), k1=10, k2=3, lam=0.6)[0]
        order = list(np.argsort(d))
    else:
        order = list(np.argsort(-s))
    if confirm is not None and prior is not None:
        a = order[confirm - 1]
        ok = {j for j in range(len(meta)) if j == a or time_ok(meta[a], meta[j], prior, "pair")}
        order = [j for j in order if j in ok] + [j for j in order if j not in ok]  # keep the order, push the rest down
    return [(int(j), float(s[j])) for j in order[:topk]]


def time_prior_for(args):
    if args.videos or args.time_prior == "none" or args.scen not in TRAIN_FOR:
        return None
    return learn_time_prior(TRAIN_FOR[args.scen])


def write_outputs(args, arch, queries, ranked, meta, thumbs, extra=None):
    os.makedirs(args.out, exist_ok=True)
    res = [dict(rank=i + 1, score=s, **meta[j]) for i, (j, s) in enumerate(ranked)]
    json.dump(dict(arch=arch, query=args.query, results=res, **(extra or {})), open(os.path.join(args.out, f"{arch}_results.json"), "w"), indent=1)
    tiles = [thumb(q) for q in queries[:1]]
    cv2.putText(tiles[0], "QUERY", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    for r, (j, s) in zip(res, ranked):
        t = thumbs[j].copy()
        cv2.putText(t, f"#{r['rank']} {r['cam']} {r['t0']:.0f}s {s:.2f}", (4, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2)
        cv2.putText(t, f"#{r['rank']} {r['cam']} {r['t0']:.0f}s {s:.2f}", (4, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(os.path.join(args.out, f"{arch}_sheet.jpg"), sheet)
    print(f"\n{arch}: top-{len(res)} sightings (rank, camera, sync time span, score)")
    for r in res:
        print(f"  #{r['rank']:2d} {r['cam']:>8} t={r['t0']:7.1f}-{r['t1']:7.1f}s score {r['score']:.3f}" + (f"  cams={r['cams']}" if "cams" in r else ""))
    print("timeline (time-ordered):", " -> ".join(f"{r['cam']}@{r['t0']:.0f}s" for r in sorted(res, key=lambda r: r["t0"])))
    print(f"outputs: {os.path.join(args.out, arch + '_results.json')}, {os.path.join(args.out, arch + '_sheet.jpg')}")


def setup(args):
    gpu_guard(args.gpu_fraction)
    from reid_models import build

    return build(args.reid)


# ── shared tracklet gallery (architectures A and C) ─────────────────────────────────────────────────────────────
def add_tracklet_args(ap):
    g = ap.add_argument_group("tracklet gallery")
    g.add_argument("--detector", default="yolo26x", choices=sorted(DETECTORS))
    g.add_argument("--tracker", default="botsort", choices=["bytetrack", "botsort", "ocsort", "deepocsort", "fasttrack", "tracktrack"])
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--crops-per-tracklet", type=int, default=5)
    g.add_argument("--min-len", type=int, default=10, help="drop tracklets shorter than this (frames)")


def tracklet_gallery(args, embedder):
    """Build (or load from cache) the tracklet gallery: embeddings (N, D), metadata, thumbnails."""
    import time

    path = cache_path(args, "tracklets", f"{args.detector}/{args.tracker}/{args.imgsz}/{args.crops_per_tracklet}/{args.min_len}")
    if os.path.exists(path) and not args.rebuild:
        return load_gallery(path)
    t_all = time.time()
    det = Detector(args.detector, args.imgsz)
    emb, meta, thumbs = [], [], []
    for cam in cameras_from_args(args):
        t0 = time.time()
        tracker, rows = make_tracker(args.tracker), []
        for f, _, d in detect_video(cam, det, args.max_frames):
            rows += track_step(tracker, f, d)
        tracklets = filter_tracklets(np.array(rows, float).reshape(-1, 8), cam.roi, args.min_len)
        for tid, cs in sample_tracklet_crops(cam, tracklets, args.crops_per_tracklet).items():
            E = embed_bgr(embedder, [c for _, _, c in cs])
            area = np.array([b[2] * b[3] for _, b, _ in cs])
            emb.append(l2n((E * (area / area.sum())[:, None]).sum(0)))
            t = tracklets[tid]
            best = int(np.argmax(area))
            meta.append(dict(cam=cam.name, track=tid, t0=cam.time(t[0, 0]), t1=cam.time(t[-1, 0]),
                             frames=[int(t[0, 0]), int(t[-1, 0])], best_frame=cs[best][0], best_box=cs[best][1]))
            thumbs.append(thumb(cs[best][2]))
        print(f"{cam.name}: {len(tracklets)} tracklets kept ({time.time() - t0:.0f}s)", flush=True)
    G = np.stack(emb) if emb else np.zeros((0, 1), np.float32)
    save_gallery(path, G, meta, thumbs)
    print(f"gallery: {len(meta)} tracklets built in {time.time() - t_all:.0f}s -> {path}")
    return G, meta, thumbs


def cluster_tracklets(G, meta, tau, prior=None, mode="pair"):
    """Constrained average-linkage clustering across cameras (as exp5c): merge in decreasing similarity while the
    average similarity stays >= tau, the camera-pair time prior allows it (common.time_ok mode: "pair" = ordered
    camera pair as in training, "either" = either direction), and no camera has two time-overlapping members.
    Returns a list of member-index lists (clusters spanning >= 2 cameras)."""
    n = len(meta)
    S = G @ G.T
    cam = np.array([m["cam"] for m in meta])
    t0, t1 = np.array([m["t0"] for m in meta]), np.array([m["t1"] for m in meta])
    gap = np.maximum(0, np.maximum(t0[None] - t1[:, None], t0[:, None] - t1[None]))
    iu = np.argwhere(np.triu((S >= tau) & (cam[None] != cam[:, None]), 1))
    if prior is not None and len(iu):
        iu = iu[[time_ok(meta[i], meta[j], prior, mode) for i, j in iu]]
    iu = iu[np.argsort(-S[iu[:, 0], iu[:, 1]])] if len(iu) else iu
    parent, members = list(range(n)), {i: [i] for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in iu:
        a, b = find(i), find(j)
        if a == b:
            continue
        A, B = members[a], members[b]
        if S[np.ix_(A, B)].mean() < tau or any(cam[p] == cam[q] and gap[p, q] == 0 for p in A for q in B):
            continue
        parent[b] = a
        members[a] = A + B
        del members[b]
    return [m for m in members.values() if len({cam[i] for i in m}) >= 2]
