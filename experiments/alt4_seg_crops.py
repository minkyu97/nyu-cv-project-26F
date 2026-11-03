"""Alt C4b: background-suppressed crops. Runs YOLO26x-seg on each Re-ID crop, keeps the vehicle instance mask that
covers the crop centre best (largest mask x centrality), paints everything else mid-grey and writes a mirror of the
crop folder (same index/paths) so exp4b/exp4c can be re-run unchanged on it."""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

from common import ROOT, gpu_guard

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(ROOT, "cache", "crops_gt"))
ap.add_argument("--dst", default=os.path.join(ROOT, "cache", "crops_gt_seg"))
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()
gpu_guard(0.6)

from ultralytics import YOLO  # noqa: E402

model = YOLO(os.path.join(ROOT, "weights", "yolo26x-seg.pt") if os.path.exists(os.path.join(ROOT, "weights", "yolo26x-seg.pt")) else "yolo26x-seg.pt")
for scen in args.scen:
    index = json.load(open(os.path.join(args.src, f"index_{scen}.json")))
    os.makedirs(args.dst, exist_ok=True)
    shutil.copy(os.path.join(args.src, f"index_{scen}.json"), os.path.join(args.dst, f"index_{scen}.json"))
    kept = 0
    for i in range(0, len(index), args.bs):
        recs = index[i:i + args.bs]
        imgs = [cv2.imread(os.path.join(args.src, r["path"])) for r in recs]
        for r, im, res in zip(recs, imgs, model.predict(imgs, imgsz=320, conf=0.25, classes=[2, 5, 7], retina_masks=True, half=True, verbose=False)):
            out = im
            if res.masks is not None and len(res.masks):
                m = res.masks.data.cpu().numpy() > 0.5
                h, w = im.shape[:2]
                yy, xx = np.mgrid[0:h, 0:w]
                centre = np.exp(-(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2))
                best = int(np.argmax([(mk * centre).sum() for mk in m]))
                mask = cv2.dilate(m[best].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                if mask.mean() > 0.15:  # ignore tiny/partial masks: keep the original crop
                    out = np.where(mask[..., None], im, np.uint8(127))
                    kept += 1
            p = os.path.join(args.dst, r["path"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{scen}: {len(index)} crops, background removed on {kept} ({kept / len(index):.0%})", flush=True)
