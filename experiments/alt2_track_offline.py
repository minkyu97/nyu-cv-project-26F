"""Alt C2: detector x tracker grid on cached detections (alt1), plus the AIC-provided baselines.

Trackers are Ultralytics' built-in classes fed with cached boxes (no frames -> no global motion compensation, which a
fixed CCTV camera does not need). For each (detector, tracker) and camera: GT box recall of the raw detections, then
GT-masked MTSC metrics of the tracks. Tracks are saved for the downstream gallery check (exp5a).
AIC baselines: provided det_mask_rcnn (+ our ByteTrack) and provided mtsc_{deepsort,tc,moana}_mask_rcnn tracks.
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

from common import DATA, OUT, SPLIT_OF, eval_tracks_vs_gt, iou_matrix, load_gt, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--scen", nargs="+", default=["S02", "S05"])
ap.add_argument("--dets", nargs="+", default=["yolo26x", "yolo26m", "rtdetr-x", "dfine-x", "rfdetr-b", "maskrcnn_aic"])
ap.add_argument("--trackers", nargs="+", default=["bytetrack", "botsort", "ocsort", "deepocsort", "fasttrack", "tracktrack"])
ap.add_argument("--aic-mtsc", nargs="*", default=["deepsort", "tc", "moana"])
ap.add_argument("--subset-from", default="rfdetr-b", help="evaluate only the cameras/frames this detector was cached on")
ap.add_argument("--tag", default="", help="suffix of the output json")
args = ap.parse_args()

from arch_lib import make_tracker, track_step  # noqa: E402  (same tracker adapter as the arch_* scripts)


def subset():
    """(scen, cam) -> number of frames, taken from the subset detector's cache stats."""
    out = {}
    for p in glob.glob(os.path.join(OUT, "alt", "dets", args.subset_from, "stats_*.json")):
        scen = os.path.basename(p).split("_")[2]
        for cam, v in json.load(open(p)).items():
            if isinstance(v, dict):
                out[(scen, cam)] = v["frames"]
    return out


def nms(a, iou=0.6):
    """Class-agnostic per-frame NMS (DETR-style detectors emit many overlapping low-score boxes)."""
    import torch
    from torchvision.ops import nms as tv_nms

    keep = []
    for f in np.unique(a[:, 0]):
        idx = np.where(a[:, 0] == f)[0]
        b = torch.tensor(np.c_[a[idx, 1:3], a[idx, 1:3] + a[idx, 3:5]], dtype=torch.float32)
        keep += idx[tv_nms(b, torch.tensor(a[idx, 5], dtype=torch.float32), iou).numpy()].tolist()
    return a[np.sort(keep)]


def load_dets(det, scen, cam, n):
    if det.endswith("+nms"):
        a = load_dets(det[:-4], scen, cam, n)
        return nms(a)
    if det == "maskrcnn_aic":
        a = np.loadtxt(os.path.join(DATA, SPLIT_OF[scen], scen, cam, "det", "det_mask_rcnn.txt"), delimiter=",", ndmin=2)
        a = np.c_[a[:, 0], a[:, 2:6], a[:, 6], np.full(len(a), 2.0)]
    else:
        a = np.load(os.path.join(OUT, "alt", "dets", det, f"{scen}_{cam}.npy"))
    return a[a[:, 0] <= n]


def run_tracker(name, dets, n):
    tr = make_tracker(name)
    by_f = collections.defaultdict(list)
    for r in dets:
        by_f[int(r[0])].append(r[1:])
    rows = []
    for f in range(1, n + 1):
        rows += track_step(tr, f, by_f.get(f, []))
    return np.array(rows, float).reshape(-1, 8)


def det_recall(dets, gt, thr):
    by_f = collections.defaultdict(list)
    for r in dets[dets[:, 5] >= thr]:
        by_f[int(r[0])].append(r[1:5])
    hit = [len(by_f.get(int(g[0]), [])) and iou_matrix(g[None, 2:6], np.array(by_f[int(g[0])])).max() >= 0.3 for g in gt]
    return float(np.mean(hit)), float(len(dets[dets[:, 5] >= thr]) / max(len({int(f) for f in gt[:, 0]}), 1))


sub = subset()
res = collections.defaultdict(dict)
for scen in args.scen:
    camlist = sorted(c for s, c in sub if s == scen)
    print(f"== {scen}: {len(camlist)} cams {camlist}, frames {[sub[(scen, c)] for c in camlist]}", flush=True)
    for det in args.dets:
        per = collections.defaultdict(list)
        for cam in camlist:
            n = sub[(scen, cam)]
            gt = load_gt(scen, cam)
            gt = gt[gt[:, 0] <= n]
            d = load_dets(det, scen, cam, n)
            r25, dpf = det_recall(d, gt, 0.25)
            per["det_recall@0.25"].append(r25)
            per["dets_per_frame@0.25"].append(dpf)
            for trk in args.trackers if det != "maskrcnn_aic" else ["bytetrack"]:
                t = run_tracker(trk, d, n)
                odir = os.path.join(OUT, "alt", "tracks", f"{det}__{trk}")
                os.makedirs(odir, exist_ok=True)
                np.save(os.path.join(odir, f"{scen}_{cam}.npy"), t)
                e = eval_tracks_vs_gt(t[:, :6], gt, frames=(1, n))
                for k in ("idf1", "idp", "idr", "recall", "num_switches", "pred_ids_per_gt_track"):
                    per[f"{trk}/{k}"].append(e[k])
        agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
        res[scen][det] = agg
        print(f"  {det:13} det-recall@.25 {agg['det_recall@0.25']:.3f} dets/frame {agg['dets_per_frame@0.25']:.1f} | " +
              " ".join(f"{t}:{agg[f'{t}/idf1']:.3f}" for t in (args.trackers if det != 'maskrcnn_aic' else ['bytetrack'])), flush=True)
    for m in args.aic_mtsc:  # tracks published with the dataset (on Mask R-CNN detections)
        per = collections.defaultdict(list)
        for cam in camlist:
            n = sub[(scen, cam)]
            gt = load_gt(scen, cam)
            t = np.loadtxt(os.path.join(DATA, SPLIT_OF[scen], scen, cam, "mtsc", f"mtsc_{m}_mask_rcnn.txt"), delimiter=",", ndmin=2)
            e = eval_tracks_vs_gt(t[:, :6], gt, frames=(1, n))
            for k in ("idf1", "idp", "idr", "recall", "num_switches", "pred_ids_per_gt_track"):
                per[k].append(e[k])
        agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
        res[scen][f"aic_mtsc_{m}_maskrcnn"] = agg
        print(f"  AIC {m:9} (Mask R-CNN) IDF1 {agg['idf1']:.3f} recall {agg['recall']:.3f} IDsw {agg['num_switches']:.0f}", flush=True)
save_json(res, f"alt2_det_tracker_grid{args.tag}.json")
