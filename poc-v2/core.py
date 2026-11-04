"""Core of the Gradio PoC for the recommended v2 system design (REPORT.md §9.5).

Terms: a "sighting" is one continuous track of one vehicle in one camera ("tracklet" in arch_lib.py and the index.json
key); a "route" is a group of sightings in different cameras clustered as the same vehicle.

Offline index (build_index.py), once per set of cameras:
    YOLO26x 640 -> BoT-SORT (no GMC, no Re-ID) -> sighting filter (length, ROI, parked) -> 5 crops per sighting
    -> Re-ID: SigLIP2-B fine-tuned on S01/S03/S04 -> box-area weighted sighting embedding
    -> (1) sighting index (numpy)  (2) route index = cross-camera clusters (average linkage, tau 0.75,
       camera-pair travel-time prior learned from training GT, no time-overlap within a camera); the server can
       re-cluster the stored embeddings at start with another tau / a direction-agnostic prior (Engine options)
Online (app.py):
    photo -> sightings + route candidates (clusters) scoring at least the threshold
    -> "not found" if the best score is below the S02-tuned threshold
    -> user confirms a sighting -> re-rank by the camera-pair time prior -> timeline + map; frames of any sighting;
       route video (the original clips of a route's sightings joined in time order, with our tracker's boxes).
All heavy lifting reuses arch_lib.py (a copy of experiments/arch_lib.py, the code of the arch_a/c scripts in REPORT.md §9).
"""
import collections
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:  # common.py, arch_lib.py, reid_models.py live next to this file
    sys.path.insert(0, HERE)
import arch_lib as L  # noqa: E402
from common import TRAIN_FOR, cam_dir, iou_matrix, learn_time_prior, load_gt, load_roi, time_ok  # noqa: E402

NOT_FOUND_THRESHOLD = 0.654  # image -> sighting cosine, F1-optimal on S02 for ft_siglip2b_s134 (REPORT.md §9.3.3)
VIDEO_DIR = os.path.join(tempfile.gettempdir(), "cityflow_demo_route_videos")  # generated route videos (cache)
VIDEO_FORMAT = 5  # bump when the look of route videos changes, so cached files are not reused
TAU = {"ft_siglip2b_s134": 0.75, "ft_clipreid_s134": 0.85, "siglip2_b": 0.93, "clipreid_pt_c05": 0.94, "siglip2_reid": 0.76}


# ── offline index ───────────────────────────────────────────────────────────────────────────────────────────────
def camera_gps(scen, cam):
    """Approximate (lat, lon) of the area a camera looks at: ROI centroid mapped through the inverse of the
    GPS->image homography in calibration.txt. None if the camera has no calibration."""
    try:
        H = None
        for line in open(os.path.join(cam_dir(scen, cam), "calibration.txt")):
            if line.startswith("Homography matrix"):
                H = np.array([[float(v) for v in r.split()] for r in line.split(":", 1)[1].split(";")])
        ys, xs = np.nonzero(load_roi(scen, cam))
        g = np.linalg.inv(H) @ np.array([xs.mean(), ys.mean(), 1.0])
        return [float(g[0] / g[2]), float(g[1] / g[2])]
    except (OSError, TypeError, ValueError, np.linalg.LinAlgError):
        return None


def gt_labels(tracklets, gt, iou_thr=0.3):
    """GT vehicle id of each tracklet, same rule as exp5a (evaluation display only): majority id of per-frame
    Hungarian matches with IoU >= iou_thr, kept if it covers >= max(3, 50%) of the tracklet frames inside that
    id's annotated span. -> {tid: gt id or -1}"""
    from scipy.optimize import linear_sum_assignment

    gt_by_f, by_f = collections.defaultdict(list), collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for tid, t in tracklets.items():
        for r in t:
            by_f[int(r[0])].append((tid, r))
    votes = collections.defaultdict(collections.Counter)
    for f, items in by_f.items():
        if f not in gt_by_f:
            continue
        gf, pf = np.array(gt_by_f[f]), np.array([r for _, r in items])
        m = iou_matrix(pf[:, 2:6], gf[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_thr:
                votes[items[i][0]][int(gf[j, 1])] += 1
    span = {int(i): (gt[gt[:, 1] == i, 0].min(), gt[gt[:, 1] == i, 0].max()) for i in np.unique(gt[:, 1])}
    out = {}
    for tid, t in tracklets.items():
        gid, cnt = votes[tid].most_common(1)[0] if votes[tid] else (-1, 0)
        if gid >= 0:
            inside = int(((t[:, 0] >= span[gid][0]) & (t[:, 0] <= span[gid][1])).sum())
            gid = gid if cnt >= max(3, 0.5 * inside) else -1
        out[tid] = int(gid)
    return out


def build_index(out, scen="S05", cams=None, max_frames=1000, videos=None, offsets=None, fps=10.0, reid="ft_siglip2b_s134",
                detector="yolo26x", imgsz=640, tracker="botsort", crops=5, min_len=10, tau=None, gpu_fraction=0.6):
    t_all = time.time()
    ns = SimpleNamespace(scen=scen, cams=cams, videos=videos, offsets=offsets, fps=fps)
    L.gpu_guard(gpu_fraction)
    from reid_models import build

    embedder, det = build(reid), L.Detector(detector, imgsz)
    emb, meta, thumbs, rows, cameras = [], [], [], [], {}
    for cam in L.cameras_from_args(ns):
        t0 = time.time()
        trk, raw = L.make_tracker(tracker), []
        for f, _, d in L.detect_video(cam, det, max_frames):
            raw += L.track_step(trk, f, d)
        tracklets = L.filter_tracklets(np.array(raw, float).reshape(-1, 8), cam.roi, min_len)
        labels = None
        if cam.scen:
            try:
                labels = gt_labels(tracklets, load_gt(cam.scen, cam.name))
            except OSError:  # no GT (e.g. S06)
                labels = None
        for tid, cs in L.sample_tracklet_crops(cam, tracklets, crops).items():
            E = L.embed_bgr(embedder, [c for _, _, c in cs])
            area = np.array([b[2] * b[3] for _, b, _ in cs])
            t, best = tracklets[tid], int(np.argmax(area))
            rows.append(np.c_[np.full(len(t), len(meta)), t[:, [0, 2, 3, 4, 5]]])
            emb.append(L.l2n((E * (area / area.sum())[:, None]).sum(0)))
            meta.append(dict(cam=cam.name, track=int(tid), t0=float(cam.time(t[0, 0])), t1=float(cam.time(t[-1, 0])),
                             frames=[int(t[0, 0]), int(t[-1, 0])], n=len(t), best_frame=int(cs[best][0]), best_box=cs[best][1],
                             gt_id=None if labels is None else labels.get(tid, -1)))
            thumbs.append(L.thumb(cs[best][2]))
        cameras[cam.name] = dict(path=cam.path, offset=float(cam.offset), fps=float(cam.fps), frames=max_frames,
                                 gps=camera_gps(cam.scen, cam.name) if cam.scen else None)
        print(f"{cam.name}: {len(tracklets)} sightings ({time.time() - t0:.0f}s)", flush=True)
    G = np.stack(emb).astype(np.float32)
    use_prior = not videos and scen in TRAIN_FOR
    prior = learn_time_prior(TRAIN_FOR[scen]) if use_prior else None
    tau = TAU.get(reid, 0.8) if tau is None else tau
    clusters = L.cluster_tracklets(G, meta, tau, prior)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "index.npz"), emb=G, thumbs=np.stack(thumbs).astype(np.uint8),
                        rows=np.concatenate(rows).astype(np.float32))
    config = dict(scen=None if videos else scen, cams=list(cameras), max_frames=max_frames, reid=reid, detector=detector, imgsz=imgsz,
                  tracker=tracker, crops=crops, min_len=min_len, tau=tau, time_prior=use_prior, built=time.strftime("%Y-%m-%d %H:%M"),
                  build_s=round(time.time() - t_all, 1))
    json.dump(dict(config=config, cameras=cameras, tracklets=meta, clusters=[[int(i) for i in c] for c in clusters]),
              open(os.path.join(out, "index.json"), "w"), indent=1)
    print(f"index: {len(meta)} sightings, {len(clusters)} multi-camera routes, {time.time() - t_all:.0f}s -> {out}")
    return out


# ── online search ───────────────────────────────────────────────────────────────────────────────────────────────
class Engine:
    def __init__(self, index_dir, gpu_fraction=0.3, tau=None, time_prior="ordered"):
        """tau / time_prior: route clustering settings. Default: the routes stored in the index (built with the
        index's tau and the ordered camera-pair prior). With another tau or time_prior="either", the routes are
        re-clustered from the stored embeddings at start (~0.1 s for the demo index; no re-indexing)."""
        self.index_dir = os.path.abspath(index_dir)
        self.index_stamp = os.path.getmtime(os.path.join(index_dir, "index.npz"))  # rebuilt index -> new video cache keys
        z = np.load(os.path.join(index_dir, "index.npz"))
        self.G, self.thumbs, rows = z["emb"], z["thumbs"], z["rows"]
        info = json.load(open(os.path.join(index_dir, "index.json")))
        self.cfg, self.cameras, self.meta, self.clusters = info["config"], info["cameras"], info["tracklets"], info["clusters"]
        order = np.argsort(rows[:, 0], kind="stable")
        rows = rows[order]
        cuts = np.searchsorted(rows[:, 0], np.arange(len(self.meta) + 1))
        self.track_rows = [rows[cuts[i]:cuts[i + 1], 1:] for i in range(len(self.meta))]  # [frame, x, y, w, h]
        self.prior = learn_time_prior(TRAIN_FOR[self.cfg["scen"]]) if self.cfg.get("time_prior") else None
        if time_prior not in ("ordered", "either"):
            raise ValueError(f"time_prior must be 'ordered' or 'either', not {time_prior!r}")
        self.time_mode = "either" if time_prior == "either" else "pair"  # also used by the re-ranking of tab 3
        self.tau = self.cfg["tau"] if tau is None else float(tau)
        self.reclustered = self.tau != self.cfg["tau"] or (self.time_mode != "pair" and self.prior is not None)
        if self.reclustered:
            self.clusters = L.cluster_tracklets(self.G, self.meta, self.tau, self.prior, self.time_mode)
        in_cluster = {i for c in self.clusters for i in c}
        self.groups = self.clusters + [[i] for i in range(len(self.meta)) if i not in in_cluster]
        self.lock = threading.Lock()
        self.caps = {}
        L.gpu_guard(gpu_fraction)
        from reid_models import build

        self.embedder = build(self.cfg["reid"])
        self.has_gt = any(m["gt_id"] is not None for m in self.meta)

    # query helpers
    def embed(self, rgb):
        from PIL import Image

        with self.lock:
            return L.l2n(self.embedder([Image.fromarray(rgb)])[0])

    def read_frame(self, cam, frame):
        with self.lock:
            cap = self.caps.get(cam) or self.caps.setdefault(cam, cv2.VideoCapture(self.cameras[cam]["path"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
            ok, img = cap.read()
        return img if ok else None

    def dataset_queries(self, limit=150):
        """GT vehicles that appear in >= 2 indexed cameras. Query = the largest GT box of that vehicle within the
        indexed frames, in the camera where it is largest. -> list of dict(label, cam, frame, box, gt_id, cams)."""
        if not self.has_gt or not self.cfg.get("scen"):
            return []
        cams_of = collections.defaultdict(set)
        for m in self.meta:
            if m["gt_id"] is not None and m["gt_id"] >= 0:
                cams_of[m["gt_id"]].add(m["cam"])
        best = {}
        for cam in self.cameras:
            gt = load_gt(self.cfg["scen"], cam)
            gt = gt[gt[:, 0] <= self.cfg["max_frames"]]
            for r in gt:
                gid, area = int(r[1]), r[4] * r[5]
                if len(cams_of.get(gid, ())) >= 2 and area > best.get(gid, (0,))[0]:
                    best[gid] = (area, cam, int(r[0]), [float(v) for v in r[2:6]])
        out = []
        for gid, (_, cam, f, box) in best.items():
            others = sorted(cams_of[gid] - {cam})
            if others:
                out.append(dict(label=f"Vehicle {gid} · query {cam} (frame {f}) · {len(others)} other indexed cameras", cam=cam, frame=f, box=box,
                                gt_id=gid, cams=others))
        return sorted(out, key=lambda d: (-len(d["cams"]), d["gt_id"]))[:limit]

    def query_crop(self, q):
        img = self.read_frame(q["cam"], q["frame"])
        return None if img is None else cv2.cvtColor(L.crop(img, q["box"]), cv2.COLOR_BGR2RGB)

    # ranking
    def sightings(self, q, exclude_cam=None):
        s = self.G @ q
        return [(int(j), float(s[j])) for j in np.argsort(-s) if self.meta[j]["cam"] != exclude_cam]

    def vehicles(self, q, exclude_cam=None):
        out = []
        for g in self.groups:
            mem = [i for i in g if self.meta[i]["cam"] != exclude_cam]
            if mem:
                out.append((sorted(mem, key=lambda i: self.meta[i]["t0"]), float(L.l2n(self.G[mem].mean(0)) @ q)))
        return sorted(out, key=lambda x: -x[1])

    def reorder_by_time(self, ranked, anchor):
        """Keep the score order, but move sightings incompatible with the confirmed one (camera-pair travel-time
        prior, learned on training GT) to the end. Without a prior (arbitrary videos) the order is unchanged."""
        if self.prior is None:
            return [(j, s, True) for j, s in ranked]
        a = self.meta[anchor]
        ok = [(j, s, True) for j, s in ranked if j == anchor or time_ok(a, self.meta[j], self.prior, self.time_mode)]
        bad = [(j, s, False) for j, s in ranked if not (j == anchor or time_ok(a, self.meta[j], self.prior, self.time_mode))]
        return ok + bad

    def proposed_timeline(self, reordered, anchor, thr):
        """Confirmed sighting + per other camera the best time-compatible sighting above the threshold."""
        pick, seen = [anchor], {self.meta[anchor]["cam"]}
        for j, s, ok in reordered:
            cam = self.meta[j]["cam"]
            if ok and s >= thr and cam not in seen:
                pick.append(j)
                seen.add(cam)
        return sorted(pick, key=lambda j: self.meta[j]["t0"])

    # outputs
    def thumb_rgb(self, j):
        return cv2.cvtColor(self.thumbs[j], cv2.COLOR_BGR2RGB)

    def support_frames(self, j, width=960):
        """First, best and last frame of sighting j with its box drawn -> list of (RGB image, caption)."""
        m, rows = self.meta[j], self.track_rows[j]
        mid = int(np.argmin(np.abs(rows[:, 0] - m["best_frame"])))
        if mid in (0, len(rows) - 1):  # largest box at an end: show the middle frame instead of a duplicate
            mid = len(rows) // 2
        picks = [rows[i] for i in dict.fromkeys([0, mid, len(rows) - 1])]
        cam = self.cameras[m["cam"]]
        out = []
        for r in picks:
            f = int(r[0])
            img = self.read_frame(m["cam"], f)
            if img is None:
                continue
            x, y, w, h = r[1:5]
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 4)
            t = cam["offset"] + (f - 1) / cam["fps"]
            s = width / img.shape[1]
            img = cv2.resize(img, (width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            out.append((cv2.cvtColor(img, cv2.COLOR_BGR2RGB), f"{m['cam']} frame {f} · t={t:.1f}s"))
        return out

    def _segment_frames(self, items, k, span, size, speed):
        """Frames of the k-th sighting of a route video (every speed-th frame of its clip)."""
        it, (a, b) = items[k], span
        m, cam = self.meta[it["j"]], self.cameras[self.meta[it["j"]]["cam"]]
        boxes = {int(r[0]): r[1:5] for r in self.track_rows[it["j"]]}
        cap = cv2.VideoCapture(cam["path"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, a - 1)
        try:
            for f in range(a, b + 1):
                if (f - a) % speed:
                    if not cap.grab():
                        break
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                yield _route_frame(img, boxes.get(f), *size, k, len(items), m, it, cam["offset"] + (f - 1) / cam["fps"])
        finally:
            cap.release()

    def route_video(self, items, speed=2, size=(960, 540), pad_s=1.0, progress=None):
        """Original video of each sighting of a route, in time order, joined into one video file the browser plays.

        Per sighting: its frames from pad_s before the first to pad_s after the last tracked frame, with our tracker's box
        (green), an enlarged inset of the vehicle when it is small, and a two-line header: sighting number, position in the
        route, camera and synchronized time of the frame; score, ground-truth mark, "confirmed", untracked context frames.
        The demo builds every video at speed 1 (all frames); the playback speed is set in the browser.
        speed N keeps every N-th frame at the source fps. With ffmpeg (conda-forge, in the demo env) the sightings are
        encoded in parallel to H.264 and joined without re-encoding (.mp4); without it, OpenCV writes VP8 (.webm, ~8x
        slower). items: dicts with j, num (sighting number of the search), score, correct (True/False/None), confirmed (optional).
        progress(fraction) is called from this thread only. Cached per route and speed."""
        js = [it["j"] for it in items]
        shown = [(it.get("num"), round(it["score"], 2), it.get("correct"), bool(it.get("confirmed"))) for it in items]  # drawn in the header
        key = hashlib.sha1(repr((VIDEO_FORMAT, self.index_dir, self.index_stamp, js, shown, speed, size, pad_s)).encode()).hexdigest()[:16]
        ffmpeg = _ffmpeg()
        out = os.path.join(VIDEO_DIR, f"route_{key}.{'mp4' if ffmpeg else 'webm'}")
        if os.path.exists(out):
            return out
        os.makedirs(VIDEO_DIR, exist_ok=True)
        spans = []
        for it in items:
            m, rows = self.meta[it["j"]], self.track_rows[it["j"]]
            pad = int(round(pad_s * self.cameras[m["cam"]]["fps"]))
            spans.append((max(1, int(rows[0, 0]) - pad), int(rows[-1, 0]) + pad))
        fps = self.cameras[self.meta[js[0]]["cam"]]["fps"]
        W, H = size
        total = sum(len(range(a, b + 1, speed)) for a, b in spans)
        done, lock = [0], threading.Lock()

        def report():  # call only from this (the caller's) thread: gr.Progress ignores updates from other threads
            if progress:
                progress(min(done[0] / max(total, 1), 1.0))

        if ffmpeg:
            import subprocess
            from concurrent.futures import ThreadPoolExecutor, wait

            def encode(k):
                seg = os.path.join(VIDEO_DIR, f"route_{key}_{k:02d}.mp4")
                proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                         "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                                         "-pix_fmt", "yuv420p", "-threads", "4", seg], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    for fr in self._segment_frames(items, k, spans[k], size, speed):
                        proc.stdin.write(fr.tobytes())
                        with lock:
                            done[0] += 1
                finally:
                    proc.stdin.close()
                    err = proc.stderr.read().decode(errors="replace")
                    proc.wait()
                if proc.returncode:
                    raise RuntimeError(f"ffmpeg failed on sighting {k + 1}: {err.strip()[-300:]}")
                return seg

            with ThreadPoolExecutor(max_workers=min(4, len(items))) as ex:
                futs = [ex.submit(encode, k) for k in range(len(items))]
                pending = set(futs)
                while pending:
                    _, pending = wait(pending, timeout=0.2)
                    report()
                segs = [f.result() for f in futs]
            lst = os.path.join(VIDEO_DIR, f"route_{key}.txt")
            with open(lst, "w") as f:
                f.writelines(f"file '{p}'\n" for p in segs)
            tmp = os.path.join(VIDEO_DIR, f"route_{key}.part.mp4")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                            "-movflags", "+faststart", tmp], check=True, capture_output=True)
            for p in segs + [lst]:
                os.remove(p)
        else:
            tmp = os.path.join(VIDEO_DIR, f"route_{key}.part.webm")  # the extension selects the container
            wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"VP80"), fps, (W, H))
            if not wr.isOpened():
                raise RuntimeError("no video encoder: install ffmpeg (conda-forge) or an OpenCV build with VP8")
            try:
                for k in range(len(items)):
                    for fr in self._segment_frames(items, k, spans[k], size, speed):
                        wr.write(fr)
                        done[0] += 1
                        if done[0] % 10 == 0:
                            report()
            finally:
                wr.release()
        os.replace(tmp, out)
        return out


# ── route video frames (OpenCV Hershey fonts: ASCII only) ───────────────────────────────────────────────────────
def _fit(img, W, H):
    """Letterbox img into a W x H canvas -> (canvas, scale, x offset, y offset)."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    canvas = np.zeros((H, W, 3), np.uint8)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, s, ox, oy


def _gt_text(it):
    c = it.get("correct")
    return ("GT: same vehicle", (90, 220, 90)) if c is True else ("GT: other vehicle", (80, 80, 240)) if c is False else ("GT: unknown", (230, 200, 120))


def _ffmpeg():
    """ffmpeg next to this Python (conda env bin, works without activating the env) or on PATH; None if missing."""
    p = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    return p if os.access(p, os.X_OK) else shutil.which("ffmpeg")


def _text(img, txt, org, scale, color=(255, 255, 255), thick=1, box=False):
    """Text, optionally on a dark box. No outline: OpenCV 5 draws thicker text with a wider font, so outlines misalign."""
    if box:
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = org
        img[max(0, y - th - 5):y + base + 3, max(0, x - 5):x + tw + 5] //= 3
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _route_frame(img, box, W, H, k, n, m, it, t):
    """One output frame: letterboxed source frame, our box, enlarged inset of a small vehicle, two-line header."""
    frame, s, ox, oy = _fit(img, W, H)
    bar = 62
    if box is not None:
        x, y, w, h = (float(v) for v in box)
        p1 = (int(ox + x * s), int(oy + y * s))
        p2 = (int(ox + (x + w) * s), int(oy + (y + h) * s))
        if p2[1] - p1[1] < 0.22 * H:  # small on screen: inset of the box region, in the quadrant opposite the vehicle
            x0, y0 = int(max(0, x - 0.25 * w)), int(max(0, y - 0.25 * h))
            x1, y1 = int(min(img.shape[1], x + 1.25 * w)), int(min(img.shape[0], y + 1.25 * h))
            crop = img[y0:y1, x0:x1]
            if crop.size:
                z = min(0.36 * H / crop.shape[0], 0.4 * W / crop.shape[1])
                iw, ih = max(1, int(crop.shape[1] * z)), max(1, int(crop.shape[0] * z))
                inset = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_LINEAR)
                cv2.rectangle(inset, (int((x - x0) * z), int((y - y0) * z)), (int((x + w - x0) * z), int((y + h - y0) * z)), (0, 255, 0), 2)
                cx, cy = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
                X = 8 if cx > W / 2 else W - iw - 8
                Y = bar + 8 if cy > H / 2 else H - ih - 8
                frame[Y:Y + ih, X:X + iw] = inset
                cv2.rectangle(frame, (X - 1, Y - 1), (X + iw, Y + ih), (0, 255, 0), 2)
                _text(frame, f"zoom {z / s:.1f}x", (X + 8, Y + ih - 10), 0.5, box=True)
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 3)
    frame[:bar] = (frame[:bar] * 0.3).astype(np.uint8)
    num = it.get("num")
    head = (f"Sighting #{num}" if num is not None else "Sighting") + f"   {k + 1}/{n}   {m['cam']}   t = {t:6.1f} s"
    _text(frame, head, (10, 27), 0.8, thick=2)
    gt, gt_col = _gt_text(it)
    info = f"score {it['score']:.2f}   {gt}" + ("   confirmed" if it.get("confirmed") else "")
    if box is None:
        info, gt_col = info + "   (not tracked)", (180, 180, 180)
    _text(frame, info, (12, 52), 0.55, gt_col)
    return frame


# ── figures (English labels: matplotlib has no Korean font by default) ─────────────────────────────────────────
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_to_rgb(fig, dpi=150):
    """Render a matplotlib figure to an RGB array (crisp enough for full-screen viewing) and free the figure."""
    import io

    plt = _plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def timeline_figure(eng, items, title):
    """items: list of dict(j, score, confirmed, correct) in time order."""
    plt = _plt()
    cams = sorted({eng.meta[it["j"]]["cam"] for it in items}) or ["-"]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(cams) + 1.6))
    for it in items:
        m = eng.meta[it["j"]]
        y = cams.index(m["cam"])
        color = "tab:green" if it.get("correct") is True else "tab:red" if it.get("correct") is False else "tab:blue"
        ax.barh(y, max(m["t1"] - m["t0"], 0.5), left=m["t0"], height=0.5, color=color, alpha=0.75,
                edgecolor="black" if it.get("confirmed") else "none", linewidth=2)
        ax.text(m["t1"] + 0.5, y, f"{it['score']:.2f}", va="center", fontsize=8)
    mids = [((eng.meta[it["j"]]["t0"] + eng.meta[it["j"]]["t1"]) / 2, cams.index(eng.meta[it["j"]]["cam"])) for it in items]
    if len(mids) > 1:
        ax.plot(*zip(*mids), "k--", lw=1, alpha=0.6)
    ax.set_yticks(range(len(cams)), cams)
    ax.set_xlabel("synchronized time (s)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def map_figure(eng, route, title):
    """Camera positions (from calibration homographies) and the route in time order. Left: all indexed cameras,
    right: zoom on the route (cameras of one intersection are only tens of metres apart)."""
    plt = _plt()
    from matplotlib.patches import Rectangle

    pos = {c: v["gps"] for c, v in eng.cameras.items() if v.get("gps")}
    if not pos:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.text(0.5, 0.5, "no camera calibration (GPS) for this index", ha="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    lat0, lon0 = np.mean([p[0] for p in pos.values()]), np.mean([p[1] for p in pos.values()])
    # local east/north metres around the camera centroid (equirectangular approximation)
    xy = {c: ((p[1] - lon0) * 111320 * np.cos(np.radians(lat0)), (p[0] - lat0) * 110540) for c, p in pos.items()}
    pts = [xy[eng.meta[j]["cam"]] for j in route if eng.meta[j]["cam"] in xy]
    if pts:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    else:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        axes = [ax]

    def draw(ax, zoom):
        ax.scatter([v[0] for v in xy.values()], [v[1] for v in xy.values()], c="lightgray", s=40, zorder=1)
        for c, (x, y) in xy.items():
            ax.annotate(c, (x, y), fontsize=8 if zoom else 7, color="dimgray", xytext=(4, 4), textcoords="offset points")
        if pts:
            for a, b in zip(pts, pts[1:]):
                ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2), zorder=2)
            ax.scatter(*zip(*pts), c=range(len(pts)), cmap="viridis", s=150 if zoom else 90, zorder=3, edgecolors="black")
            for k, (x, y) in enumerate(pts):
                ax.annotate(str(k + 1), (x, y), ha="center", va="center", fontsize=8, color="white", zorder=4, weight="bold")
        ax.set_aspect("equal")
        ax.set_xlabel("east (m)")
        ax.set_ylabel("north (m)")
        ax.grid(alpha=0.2)

    draw(axes[0], False)
    axes[0].set_title("all indexed cameras", fontsize=9)
    if pts:
        P = np.array(pts)
        cx, cy = (P.min(0) + P.max(0)) / 2
        half = max(60.0, (P.max(0) - P.min(0)).max() / 2 + 40)
        draw(axes[1], True)
        axes[1].set_xlim(cx - half, cx + half)
        axes[1].set_ylim(cy - half, cy + half)
        axes[1].set_title(f"zoom on the route ({2 * half:.0f} m wide)", fontsize=9)
        axes[0].add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, fill=False, ec="tab:red", lw=1.2, zorder=5))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
