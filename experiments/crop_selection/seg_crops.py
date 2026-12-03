"""Background-removed copies of the crops: YOLO26x-seg (COCO car / bus / truck) runs on each crop, the vehicle mask that
covers the crop centre best (mask x centre weighting) is kept and dilated by 5 px, and everything else is painted mid-grey.
Crops whose best mask covers less than 15 % of the crop are kept unchanged. The copies mirror the crop folder (same index
and file names), so embed.py runs on them unchanged.

  .venv/bin/python seg_crops.py --source gt --scen S02 S05
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

from common import CACHE, ROOT, gpu_guard, save_json

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--source", choices=["gt", "yolo"], default="gt")
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()
gpu_guard(0.6)

from ultralytics import YOLO  # noqa: E402

src, dst = os.path.join(CACHE, f"crops_{args.source}"), os.path.join(CACHE, f"crops_{args.source}_seg")
w = os.path.join(ROOT, "weights", "yolo26x-seg.pt")
model = YOLO(w if os.path.exists(w) else "yolo26x-seg.pt")
summary = {}
for scen in args.scen:
    index = json.load(open(os.path.join(src, f"index_{scen}.json")))
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(src, f"index_{scen}.json"), os.path.join(dst, f"index_{scen}.json"))
    kept, cover = 0, []
    for i in range(0, len(index), args.bs):
        recs = index[i:i + args.bs]
        imgs = [cv2.imread(os.path.join(src, r["path"])) for r in recs]
        for r, im, res in zip(recs, imgs, model.predict(imgs, imgsz=320, conf=0.25, classes=[2, 5, 7], retina_masks=True, half=True, verbose=False)):
            out = im
            if res.masks is not None and len(res.masks):
                m = res.masks.data.cpu().numpy() > 0.5
                h, w_ = im.shape[:2]
                yy, xx = np.mgrid[0:h, 0:w_]
                centre = np.exp(-(((xx - w_ / 2) / (w_ / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2))
                best = int(np.argmax([(mk * centre).sum() for mk in m]))
                mask = cv2.dilate(m[best].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                if mask.mean() > 0.15:
                    out = np.where(mask[..., None], im, np.uint8(127))
                    kept += 1
                    cover.append(float(mask.mean()))
            p = os.path.join(dst, r["path"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    summary[scen] = dict(crops=len(index), background_removed=kept, share=round(kept / len(index), 3),
                         mask_area_share_median=round(float(np.median(cover)), 3) if cover else None)
    print(scen, summary[scen], flush=True)
os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
if not os.path.exists(w) and os.path.exists("yolo26x-seg.pt"):
    shutil.move("yolo26x-seg.pt", w)
save_json(dict(source=args.source, model="yolo26x-seg", summary=summary), f"seg_{args.source}_summary.json")
