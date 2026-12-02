"""Supporting figures for the tracker comparison (not needed for the metrics).

Subcommands:
  frames     Draw detections, GT and one tracker's tracks on selected frames.
             Default output: cache/figures/<tracks stem>/f<frame:04d>.jpg (Git-ignored).
  id-switch  Side-by-side FastTrack vs TrackTrack frames for the S05/c029 GT 510
             ID switch used in README.md.
             Output: results/figures/S05_c029_fasttrack_vs_tracktrack_f<frame:04d>.jpg

Both read per-frame tracks written by `track.py --save-tracks` (cache/tracks/)
and draw at half resolution. Legend: white thin = YOLO26x detection (conf>=0.1),
green thick = GT, colored+ID = track.

Usage:
  uv run python visualize.py frames --scene S02 --cam c009 \\
      --dets cache/preliminary/S02_c009_f300.npy \\
      --tracks cache/preliminary/S02_c009_bytetrack_f300_tracks.json \\
      --out cache/preliminary/S02_c009_bytetrack_f300
  uv run python visualize.py id-switch
"""

import argparse
import json
import os

import cv2
import numpy as np

from track import DATASET, DETS_DIR, HERE, SCENES, TRACKS_DIR


def scene_paths(scene, cam):
    base = os.path.join(DATASET, SCENES[scene]["split"], scene, cam)
    return os.path.join(base, "vdo.avi"), os.path.join(base, "gt", "gt.txt")


def load_tracks(path):
    return np.array(json.load(open(path)), dtype=float).reshape(-1, 8)


def at_frame(arr, f):
    return arr[arr[:, 0].astype(int) == f]


def make_palette(lo, hi):
    """Stable per-ID colors (seed 42) in the given channel range."""
    rng = np.random.default_rng(42)
    palette = {}

    def id_color(tid):
        if tid not in palette:
            palette[tid] = tuple(int(v) for v in rng.integers(lo, hi, 3))
        return palette[tid]
    return id_color


# ── frames ──────────────────────────────────────────────────────────────────
def cmd_frames(args):
    video, gt_path = scene_paths(args.scene, args.cam)
    dets_path = args.dets or os.path.join(DETS_DIR, f"{args.scene}_{args.cam}.npy")
    out = args.out or os.path.join(HERE, "cache", "figures",
                                   os.path.splitext(os.path.basename(args.tracks))[0].removesuffix("_tracks"))
    os.makedirs(out, exist_ok=True)

    dets = np.load(dets_path)
    tracks = load_tracks(args.tracks)
    gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)[:, :6]
    id_color = make_palette(80, 230)
    at = at_frame

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video}  ({total} frames)")

    for f in sorted(args.frames):
        if f < 1 or f > total:
            print(f"  frame {f}: out of range, skipped"); continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, img = cap.read()
        if not ok:
            print(f"  frame {f}: read failed"); continue

        H, W = img.shape[:2]
        img2 = cv2.resize(img, (W // 2, H // 2))
        sx, sy = 0.5, 0.5

        # detections
        for row in at(dets, f):
            x, y, w, h = row[1:5]
            cv2.rectangle(img2,
                          (int(x*sx), int(y*sy)),
                          (int((x+w)*sx), int((y+h)*sy)),
                          (200, 200, 200), 1)

        # GT
        for row in at(gt, f):
            x, y, w, h = row[2:6]
            cv2.rectangle(img2,
                          (int(x*sx), int(y*sy)),
                          (int((x+w)*sx), int((y+h)*sy)),
                          (0, 220, 0), 2)

        # tracks
        for row in at(tracks, f):
            tid = int(row[1])
            x, y, w, h = row[2:6]
            col = id_color(tid)
            x1, y1 = int(x*sx), int(y*sy)
            x2, y2 = int((x+w)*sx), int((y+h)*sy)
            cv2.rectangle(img2, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img2, str(tid), (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        # legend + counts
        n_det = len(at(dets, f))
        n_gt  = len(at(gt, f))
        n_tr  = len(at(tracks, f))
        for i, (txt, col) in enumerate([
            (f"f{f}  det={n_det}  gt={n_gt}  trk={n_tr}", (255, 255, 255)),
            ("white=det  green=GT  color=track", (180, 180, 180)),
        ]):
            cv2.putText(img2, txt, (8, 20 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        out_path = os.path.join(out, f"f{f:04d}.jpg")
        cv2.imwrite(out_path, img2, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  {out_path}  det={n_det} gt={n_gt} trk={n_tr}")

    cap.release()
    print("Done.")


# ── id-switch (S05/c029, GT 510: FastTrack keeps the ID across a 144-frame gap) ──
HIGHLIGHT_GT_ID = 510   # the subject GT track
CYAN = (255, 255, 0)    # BGR
ID_SWITCH_FRAMES = [275, 285, 429, 443]  # before-gap x2, after-gap x2


def xywh_to_xyxy(xywh):
    x,y,w,h = xywh
    return int(x),int(y),int(x+w),int(y+h)


def iou_int(a_xywh, b_xywh):
    """IoU on integer-truncated corners."""
    ax1,ay1,ax2,ay2=xywh_to_xyxy(a_xywh)
    bx1,by1,bx2,by2=xywh_to_xyxy(b_xywh)
    ix1,iy1=max(ax1,bx1),max(ay1,by1); ix2,iy2=min(ax2,bx2),min(ay2,by2)
    if ix2<=ix1 or iy2<=iy1: return 0.0
    inter=(ix2-ix1)*(iy2-iy1); ua=(ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/ua if ua>0 else 0.0


def draw_panel(img_half, tracks_at_f, dets_at_f, gt_at_f, f, label, gt_subject_xywh, id_color):
    """Draw all boxes on a half-res image; highlight the subject GT track."""
    sx, sy = 0.5, 0.5
    img = img_half.copy()

    # detections (light grey, thin)
    for row in dets_at_f:
        x,y,w,h = row[1:5]
        cv2.rectangle(img,(int(x*sx),int(y*sy)),(int((x+w)*sx),int((y+h)*sy)),(160,160,160),1)

    # GT boxes (green thick; subject GT in bright cyan; OpenCV colors are BGR)
    for row in gt_at_f:
        gid = int(row[1])
        x,y,w,h = row[2:6]
        col = CYAN if gid == HIGHLIGHT_GT_ID else (0,220,0)
        thickness = 3 if gid == HIGHLIGHT_GT_ID else 2
        cv2.rectangle(img,(int(x*sx),int(y*sy)),(int((x+w)*sx),int((y+h)*sy)),col,thickness)
        if gid == HIGHLIGHT_GT_ID:
            cv2.putText(img,f"GT{gid}",(int(x*sx),int(y*sy)-4),
                        cv2.FONT_HERSHEY_SIMPLEX,0.42,CYAN,1,cv2.LINE_AA)

    # tracks (colored+ID; the track with the highest IoU >= 0.3 against the subject GT
    # gets a magenta border)
    matched_tid = None
    if gt_subject_xywh is not None:
        best_iou = 0.3
        for row in tracks_at_f:
            iou = iou_int(gt_subject_xywh, row[2:6])
            if iou >= best_iou:
                best_iou, matched_tid = iou, int(row[1])

    for row in tracks_at_f:
        tid = int(row[1])
        x,y,w,h = row[2:6]
        x1,y1,x2,y2 = int(x*sx),int(y*sy),int((x+w)*sx),int((y+h)*sy)
        col = id_color(tid)
        cv2.rectangle(img,(x1,y1),(x2,y2),col,2)
        cv2.putText(img,str(tid),(x1,max(y1-4,12)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.38,col,1,cv2.LINE_AA)
        if tid == matched_tid:
            cv2.rectangle(img,(x1-2,y1-2),(x2+2,y2+2),(255,0,255),2)

    # panel label + subject ID annotation
    subject_txt = f"GT510 -> {matched_tid}" if matched_tid is not None else "GT510: no match"
    for i,(txt,c) in enumerate([
        (f"f{f}  {label}", (255,255,255)),
        (subject_txt,(255,0,255)),
        ("grey=det  green=GT  cyan=GT510  colored=track",(160,160,160)),
    ]):
        cv2.putText(img,txt,(8,16+i*16),cv2.FONT_HERSHEY_SIMPLEX,0.40,c,1,cv2.LINE_AA)

    return img


def cmd_id_switch(args):
    video_path, gt_path = scene_paths("S05", "c029")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    ft_tracks = load_tracks(os.path.join(TRACKS_DIR, "S05_c029_fasttrack_f1000_tracks.json"))
    tt_tracks = load_tracks(os.path.join(TRACKS_DIR, "S05_c029_tracktrack_f1000_tracks.json"))
    dets = np.load(os.path.join(DETS_DIR, "S05_c029.npy"))
    gt_all = np.loadtxt(gt_path, delimiter=",", ndmin=2)[:, :6]
    gt_510 = gt_all[gt_all[:, 1] == HIGHLIGHT_GT_ID]
    gt_by_f = {}
    for row in gt_all:
        f = int(row[0])
        if f not in gt_by_f: gt_by_f[f] = []
        gt_by_f[f].append(row)
    id_color = make_palette(60, 220)

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path}  ({total} frames)")

    gt_510_by_f = {int(r[0]): r[2:6] for r in gt_510}

    for f in ID_SWITCH_FRAMES:
        if f < 1 or f > total:
            print(f"  frame {f}: out of range"); continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, raw = cap.read()
        if not ok:
            print(f"  frame {f}: read failed"); continue
        H, W = raw.shape[:2]
        half = cv2.resize(raw, (W//2, H//2))

        ft_at = at_frame(ft_tracks, f)
        tt_at = at_frame(tt_tracks, f)
        det_at = at_frame(dets, f)
        gt_at = gt_by_f.get(f, [])
        gt_xywh = gt_510_by_f.get(f)

        left  = draw_panel(half, ft_at, det_at, gt_at, f, "FastTrack", gt_xywh, id_color)
        right = draw_panel(half, tt_at, det_at, gt_at, f, "TrackTrack", gt_xywh, id_color)

        # divider
        divider = np.full((H//2, 4, 3), 220, dtype=np.uint8)
        combined = np.hstack([left, divider, right])

        # top banner describing the event
        banner_h = 30
        banner = np.zeros((banner_h, combined.shape[1], 3), dtype=np.uint8)
        if f < 400:
            txt = f"BEFORE GAP (f{f}): both trackers active on GT510"
        else:
            txt = f"AFTER GAP (f{f}): FT keeps ID 290; TT assigns new ID"
        cv2.putText(banner, txt, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 100), 1, cv2.LINE_AA)
        out_img = np.vstack([banner, combined])

        out_path = os.path.join(out_dir, f"S05_c029_fasttrack_vs_tracktrack_f{f:04d}.jpg")
        cv2.imwrite(out_path, out_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  {out_path}")

    cap.release()
    print("Done.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("frames", help="draw detections, GT and tracks on selected frames")
    fr.add_argument("--scene", required=True, choices=sorted(SCENES))
    fr.add_argument("--cam", required=True)
    fr.add_argument("--tracks", required=True, help="tracks JSON from track.py --save-tracks")
    fr.add_argument("--dets", default=None, help="detection cache (default: cache/dets/yolo26x/<SCENE>_<cam>.npy)")
    fr.add_argument("--frames", nargs="+", type=int, default=[1, 50, 100, 200, 299])
    fr.add_argument("--out", default=None, help="output directory (default: cache/figures/<tracks stem>/)")
    sw = sub.add_parser("id-switch", help="S05/c029 GT 510 FastTrack vs TrackTrack comparison frames")
    sw.add_argument("--out-dir", default=os.path.join(HERE, "results", "figures"))
    args = ap.parse_args()
    {"frames": cmd_frames, "id-switch": cmd_id_switch}[args.cmd](args)


if __name__ == "__main__":
    main()
