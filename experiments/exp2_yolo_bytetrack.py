"""Exp 2: YOLO (COCO-pretrained, vehicle classes) + ByteTrack single-camera tracking on whole videos.

Streams frames one by one (constant memory), saves MOT rows [frame, id, x, y, w, h, score, cls] per camera
and evaluates against the partial CityFlow GT.
"""
import argparse
import os
import time

import numpy as np

from common import OUT, ROOT, Timer, cams, eval_tracks_vs_gt, gpu_guard, iter_frames, load_gt, save_json, video_path

ap = argparse.ArgumentParser()
ap.add_argument("--scen", nargs="+", default=["S02"])
ap.add_argument("--cams", nargs="*", default=None)
ap.add_argument("--model", default="yolo26x.pt")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--tracker", default="bytetrack.yaml")
ap.add_argument("--conf", type=float, default=0.1)
ap.add_argument("--max-frames", type=int, default=None)
ap.add_argument("--tag", default="yolo26x_1280_bytetrack")
args = ap.parse_args()
gpu_guard(0.6)

from ultralytics import YOLO  # noqa: E402

VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck
odir = os.path.join(OUT, "exp2_tracks", args.tag)
os.makedirs(odir, exist_ok=True)
summary = {}
for scen in args.scen:
    for cam in args.cams or cams(scen):
        model = YOLO(os.path.join(ROOT, "weights", args.model))  # fresh tracker state per camera
        rows = []
        n = 0
        t_warm = None  # fps without the first 30 frames (model fuse / cudnn autotune / tracker init)
        with Timer() as t:
            for f, frame in iter_frames(video_path(scen, cam), 1, args.max_frames):
                n += 1
                if n == 31:
                    t_warm = time.time()
                res = model.track(frame, persist=True, tracker=args.tracker, classes=VEHICLE_CLASSES, conf=args.conf,
                                  imgsz=args.imgsz, half=True, verbose=False)[0]
                b = res.boxes
                if b is None or b.id is None:
                    continue
                xyxy = b.xyxy.cpu().numpy()
                for (x0, y0, x1, y1), tid, s, c in zip(xyxy, b.id.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                    rows.append([f, int(tid), x0, y0, x1 - x0, y1 - y0, float(s), int(c)])
        pred = np.array(rows, float).reshape(-1, 8)
        np.save(os.path.join(odir, f"{scen}_{cam}.npy"), pred)
        r = dict(frames=n, fps=n / t.dt, n_ids=int(len(np.unique(pred[:, 1]))) if len(pred) else 0)
        if t_warm is not None:
            r["fps_warm"] = (n - 30) / (t.t0 + t.dt - t_warm)
        try:
            r["eval"] = eval_tracks_vs_gt(pred[:, :6], load_gt(scen, cam),
                                          frames=(1, args.max_frames) if args.max_frames else None)
        except OSError:
            pass  # no GT (test scenario)
        summary[f"{scen}_{cam}"] = r
        print(scen, cam, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "eval"},
              {k: round(v, 3) for k, v in r.get("eval", {}).items()}, flush=True)
        save_json(summary, f"exp2_{args.tag}_{'_'.join(args.scen)}{'_clip' if args.max_frames else ''}.json")
