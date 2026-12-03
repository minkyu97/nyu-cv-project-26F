"""Part 2: detected tracklets. YOLO26x (COCO car / bus / truck, score >= 0.1, 640 px, fp16) + ByteTrack
(ultralytics defaults) over every frame of each camera; tracklets shorter than 10 frames, mostly outside the ROI or static
(parked) are dropped. Each kept tracklet gets the GT vehicle id it overlaps (common.gt_labels, evaluation only) or -1.

Writes cache/yolo_tracklets/<scen>_<cam>.npy (rows [frame, id, x, y, w, h, score, cls]), <scen>_<cam>_labels.json, and
results/yolo_tracklets_<scen>.json with per-camera counts.

  .venv/bin/python yolo_tracklets.py --scen S05
"""
import argparse
import json
import os

import numpy as np

from common import CACHE, ROOT, cams, gpu_guard, gt_labels, iter_frames, load_gt, load_roi, save_json, video_path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S05")
ap.add_argument("--cams", nargs="*", default=None)
ap.add_argument("--bs", type=int, default=8)
args = ap.parse_args()
gpu_guard(0.6)

from ultralytics import YOLO  # noqa: E402
from ultralytics.trackers.track import TRACKER_MAP  # noqa: E402
from ultralytics.utils import YAML, IterableSimpleNamespace  # noqa: E402
from ultralytics.utils.checks import check_yaml  # noqa: E402

COCO_VEHICLES = [2, 5, 7]  # car, bus, truck


class _Dets:
    """Minimal stand-in for ultralytics Boxes (numpy), as read by the ultralytics trackers."""

    def __init__(self, tlwh, conf, cls):
        self.tlwh, self.conf, self.cls = tlwh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.tlwh[i], self.conf[i], self.cls[i])

    @property
    def xywh(self):
        return np.c_[self.tlwh[:, :2] + self.tlwh[:, 2:] / 2, self.tlwh[:, 2:]]

    @property
    def xyxy(self):
        return np.c_[self.tlwh[:, :2], self.tlwh[:, :2] + self.tlwh[:, 2:]]


def track(model, video):
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    trk = TRACKER_MAP[cfg.tracker_type](args=cfg)
    rows, buf = [], []

    def flush():
        for (f, _), r in zip(buf, model.predict([b[1] for b in buf], imgsz=640, conf=0.1, classes=COCO_VEHICLES, half=True, verbose=False)):
            xyxy = r.boxes.xyxy.cpu().numpy()
            d = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].astype(np.float32)
            out = np.asarray(trk.update(_Dets(d[:, :4], d[:, 4], d[:, 5]), img=None)).reshape(-1, 8)
            rows.extend([f, tid, x0, y0, x1 - x0, y1 - y0, s, c] for x0, y0, x1, y1, tid, s, c, _ in out)
        buf.clear()

    for f, frame in iter_frames(video):
        buf.append((f, frame))
        if len(buf) == args.bs:
            flush()
    if buf:
        flush()
    return np.array(rows, float).reshape(-1, 8)


def filter_tracklets(tracks, roi, min_len=10, min_move=0.75):
    """Drop short, mostly outside-ROI (bottom centre) and static tracklets -> {tid: rows sorted by frame}"""
    keep = {}
    H, W = roi.shape
    for tid in np.unique(tracks[:, 1]) if len(tracks) else []:
        t = tracks[tracks[:, 1] == tid]
        if len(t) < min_len:
            continue
        bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
        by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
        if roi[by, bx].mean() < 0.5:
            continue
        c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
        if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
            continue
        keep[int(tid)] = t[np.argsort(t[:, 0])]
    return keep


w = os.path.join(ROOT, "weights", "yolo26x.pt")
model = YOLO(w if os.path.exists(w) else "yolo26x.pt")
odir = os.path.join(CACHE, "yolo_tracklets")
os.makedirs(odir, exist_ok=True)
per_cam = {}
for cam in args.cams or cams(args.scen):
    raw = track(model, video_path(args.scen, cam))
    trs = filter_tracklets(raw, load_roi(args.scen, cam))
    gt = load_gt(args.scen, cam)
    lab = gt_labels(trs, gt)
    np.save(os.path.join(odir, f"{args.scen}_{cam}.npy"), np.concatenate(list(trs.values())) if trs else np.zeros((0, 8)))
    with open(os.path.join(odir, f"{args.scen}_{cam}_labels.json"), "w") as fh:
        json.dump(lab, fh)
    linked = [g for g in lab.values() if g >= 0]
    per_cam[cam] = dict(raw_tracks=int(len(np.unique(raw[:, 1]))) if len(raw) else 0, tracklets=len(trs), gt_linked=len(linked),
                        gt_vehicles=int(len(np.unique(gt[:, 1]))), gt_vehicles_covered=len(set(linked)))
    print(cam, per_cam[cam], flush=True)
tot = {k: sum(v[k] for v in per_cam.values()) for k in next(iter(per_cam.values()))}
tot["gt_linked_share"] = round(tot["gt_linked"] / max(tot["tracklets"], 1), 3)
tot["gt_vehicle_coverage"] = round(tot["gt_vehicles_covered"] / max(tot["gt_vehicles"], 1), 3)
tot["tracklets_per_covered_gt_vehicle"] = round(tot["gt_linked"] / max(tot["gt_vehicles_covered"], 1), 3)
print("total", tot)
save_json(dict(scen=args.scen, detector="yolo26x 640 conf 0.1", tracker="bytetrack (ultralytics defaults)",
               filter=dict(min_len=10, roi=True, min_move=0.75), per_camera=per_cam, total=tot), f"yolo_tracklets_{args.scen}.json")
