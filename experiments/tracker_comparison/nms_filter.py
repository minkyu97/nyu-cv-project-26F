"""Write NMS-filtered copies of detection caches (class-agnostic NMS before tracking, as in main's pipeline).

Reproduces vehicle_search/vehicle_search/track.py::nms and ::apply_nms at commit fd36099 (main, merge of #11,
experiments/detector_tracker_search): per frame, greedy class-agnostic NMS on the cached boxes; boxes in decreasing
score order (stable sort); a box is dropped if its IoU with a kept higher-scoring box exceeds `iou` (IoU equal to
`iou` is kept); the kept rows keep their original order. #11 uses iou = 0.40.

Input : <src>/<SCENE>_<cam>.npy + .json (written by detect.py or detect_fp16b8.py)
Output: <dst>/<SCENE>_<cam>.npy + .json; the JSON is the source stats with `cache_file` pointing at the new file and an
        `nms` block (iou, rows before/after, source cache and its SHA-256, this script's reference commit).
The source caches are only read. An existing output is never overwritten (the camera is skipped if complete).

Usage:
  uv run --locked python nms_filter.py --src cache/full/dets/yolo26x --dst cache/full/dets_nms040/yolo26x --iou 0.40
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

REFERENCE = "vehicle_search/vehicle_search/track.py::nms, ::apply_nms at fd36099 (main, #11)"


def nms(boxes, scores, iou):
    """Class-agnostic greedy NMS of xywh boxes (verbatim from vehicle_search track.py at fd36099).
    -> indices of the kept boxes, highest score first."""
    order = np.argsort(-scores, kind="stable")
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        iw = np.clip(np.minimum(x1[i], x1[rest]) - np.maximum(x0[i], x0[rest]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[rest]) - np.maximum(y0[i], y0[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-9) <= iou]
    return np.array(keep, int)


def apply_nms(dets, iou):
    """Per-frame NMS of rows [frame, x, y, w, h, score, cls]; row order is kept (verbatim from fd36099)."""
    keep = []
    for f in np.unique(dets[:, 0]):
        idx = np.where(dets[:, 0] == f)[0]
        keep.extend(idx[nms(dets[idx, 1:5], dets[idx, 5], iou)])
    return dets[np.sort(np.array(keep, int))]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory of source caches (read only)")
    ap.add_argument("--dst", required=True, help="new directory for the filtered caches")
    ap.add_argument("--iou", type=float, default=0.40)
    args = ap.parse_args()
    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    if src == dst:
        sys.exit("ERROR: --dst must differ from --src")
    srcs = sorted(glob.glob(os.path.join(src, "S[0-9][0-9]_c[0-9][0-9][0-9].npy")))
    if not srcs:
        sys.exit(f"ERROR: no caches in {src}")
    os.makedirs(dst, exist_ok=True)
    done = 0
    for npy in srcs:
        name = os.path.basename(npy)
        stats_in = os.path.splitext(npy)[0] + ".json"
        out_npy = os.path.join(dst, name)
        out_json = os.path.splitext(out_npy)[0] + ".json"
        if not os.path.exists(stats_in):
            sys.exit(f"ERROR: {stats_in} missing (incomplete source cache)")
        if os.path.exists(out_json):  # the JSON is written last: present = complete
            print(f"{name}: skip (exists)")
            continue
        if os.path.exists(out_npy):
            os.remove(out_npy)  # left by an interrupted run of this script, in dst only
        dets = np.load(npy)
        kept = apply_nms(dets, args.iou) if len(dets) else dets
        np.save(out_npy, kept)
        stats = json.load(open(stats_in))
        stats["nms"] = dict(enabled=True, iou=args.iou, class_agnostic=True, reference=REFERENCE,
                            rows_before=int(len(dets)), rows_after=int(len(kept)),
                            source_cache=npy, source_sha256=sha256(npy), source_stats=stats_in)
        stats["cache_file"] = out_npy
        stats["dets_per_frame_before_nms"] = stats.get("dets_per_frame")
        stats["dets_per_frame"] = float(len(kept) / max(stats["frames_processed"], 1))
        tmp = out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(stats, f, indent=2)
        os.replace(tmp, out_json)
        done += 1
        print(f"{name}: {len(dets)} -> {len(kept)} rows ({100 * (1 - len(kept) / max(len(dets), 1)):.1f} % removed)",
              flush=True)
    print(f"wrote {done} cache(s) to {dst}")


if __name__ == "__main__":
    main()
