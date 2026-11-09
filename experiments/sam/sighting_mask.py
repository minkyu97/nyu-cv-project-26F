"""Test 4: pixel mask of one confirmed sighting with a SAM3.1 point prompt (instance tracking, no text prompt).

Use case: the user confirms a sighting (a YOLO26x + ByteTrack tracklet); the demo shows that vehicle's mask over the
sighting. For each selected GT vehicle of a clip:
  1. its YOLO tracklet (from yolo_clip.py) is the confirmed sighting;
  2. on the first tracklet frame whose box has at least 25 % of the tracklet's largest box area (vehicles entering the
     view are often cut by the image border), two positive points are placed on the vehicle (box centre and a point at
     70 % of the box height) as an object of its own;
  3. SAM3.1 propagates that object forwards to the end of the tracklet.
The mask boxes (largest connected component) are compared with the GT boxes and with the tracklet's own boxes.

sam3 commit f1647e8: a point-prompted object is propagated by SAM3.1 only on frames that already have cached outputs of
an earlier text-prompted propagation (the interactive "refine after detection" flow). Without a text prompt the outputs
of all other frames are empty. The session's frame cache is therefore initialised with empty entries before the
propagation (an internal field, see prime_frame_cache), which yields the point-prompted object on every frame without
running the text detector.

Writes results/sighting_mask_<scen>_<cam>.json and results/figures/sighting_mask_<scen>_<cam>.png.

  .venv/bin/python sighting_mask.py --scen S02 --cam c009 --clip 1-300 --vehicles 6
"""
import argparse
import os

import cv2
import numpy as np

from common import CACHE, OUT, Timer, gpu_guard, gt_labels, iou_matrix, load_gt, mask_to_box_largest_cc, save_json, video_path
from sam_utils import build_sam, frame_folder
from tracklets import filter_tracklets

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--clip", default="1-300", help="frames in which the vehicles are selected")
ap.add_argument("--yolo", default=None, help="YOLO tracks .npy (default: cache/tracks/yolo26x_640_bytetrack_<scen>_<cam>_1_1110.npy)")
ap.add_argument("--vehicles", type=int, default=6)
ap.add_argument("--min-len", type=int, default=60, help="minimum tracklet length (frames)")
ap.add_argument("--max-len", type=int, default=300, help="longest segment given to SAM (frames)")
ap.add_argument("--gpu-fraction", type=float, default=0.85)
args = ap.parse_args()
gpu_guard(args.gpu_fraction)
import torch  # noqa: E402

lo, hi = (int(v) for v in args.clip.split("-"))
video = video_path(args.scen, args.cam)
gt = load_gt(args.scen, args.cam)
tracks = np.load(args.yolo or os.path.join(CACHE, "tracks", f"yolo26x_640_bytetrack_{args.scen}_{args.cam}_1_1110.npy"))
tracklets = filter_tracklets(tracks[(tracks[:, 0] >= lo) & (tracks[:, 0] <= hi)], min_len=args.min_len)
labels = gt_labels(tracklets, gt)
cand = {}
for tid, t in tracklets.items():  # longest tracklet per GT vehicle
    g = labels[tid]
    if g >= 0 and (g not in cand or len(t) > len(tracklets[cand[g]])):
        cand[g] = tid
by_size = sorted(cand.items(), key=lambda kv: float(np.median(tracklets[kv[1]][:, 4] * tracklets[kv[1]][:, 5])))
pick = [by_size[i] for i in sorted({int(round(q)) for q in np.linspace(0, len(by_size) - 1, min(args.vehicles, len(by_size)))})]
print(f"{len(cand)} GT vehicles with a tracklet of >= {args.min_len} frames; selected (by box size):", [g for g, _ in pick])

predictor = build_sam("sam3.1")


def prime_frame_cache(sid, n):
    """Empty cached outputs for every frame of the session (see the module docstring)."""
    cache = predictor._all_inference_states[sid]["state"].setdefault("cached_frame_outputs", {})
    for i in range(n):
        cache.setdefault(i, {})


results, figs = [], []
for gid, tid in pick:
    t_all = tracklets[tid]
    area = t_all[:, 4] * t_all[:, 5]
    k = int(np.argmax(area >= 0.25 * area.max()))  # first frame with a box of >= 25 % of the largest area
    t = t_all[k:][: args.max_len]
    fp, f1, (x, y, w, h) = int(t[0, 0]), int(t[-1, 0]), t[0, 2:6]
    f0 = fp  # SAM segment = prompt frame .. end of the tracklet
    folder, n, (H, W) = frame_folder(video, f0, f1 - f0 + 1, f"{args.scen}_{args.cam}")
    pts = [[(x + w / 2) / W, (y + h / 2) / H], [(x + w / 2) / W, (y + 0.7 * h) / H]]
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t_session:
        sid = predictor.handle_request(dict(type="start_session", resource_path=folder, offload_video_to_cpu=True))["session_id"]
    with Timer() as t_prompt:
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, points=pts, point_labels=[1, 1], obj_id=1))
        prime_frame_cache(sid, n)
    boxes, keep_masks, other_ids = {}, {}, set()
    with Timer() as t_prop:
        for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid, propagation_direction="forward",
                                                      start_frame_index=0)):
            out, f = r["outputs"], f0 + r["frame_index"]
            for oid, m in zip(out["out_obj_ids"], out["out_binary_masks"]):
                if int(oid) != 1:
                    other_ids.add(int(oid))
                    continue
                b = mask_to_box_largest_cc(m)
                if b is not None:
                    boxes[f] = b
                    if f in (f0, (f0 + f1) // 2, f1):
                        keep_masks[f] = m.copy()
    predictor.handle_request(dict(type="close_session", session_id=sid))
    # per-frame comparison over the frames where the GT box of this vehicle exists
    yolo_box = {int(r[0]): r[2:6] for r in t}
    iou_mask, iou_yolo, agree, wrong = [], [], [], 0
    for f in range(f0, f1 + 1):
        g_all = gt[gt[:, 0] == f]
        g = g_all[g_all[:, 1] == gid]
        if not len(g):
            continue
        gb = g[0, 2:6]
        if f in boxes:
            iou_mask.append(float(iou_matrix([boxes[f]], [gb])[0, 0]))
            others = g_all[g_all[:, 1] != gid]
            if iou_mask[-1] < 0.1 and len(others) and iou_matrix([boxes[f]], others[:, 2:6]).max() >= 0.3:
                wrong += 1
        else:
            iou_mask.append(0.0)
        if f in yolo_box:
            iou_yolo.append(float(iou_matrix([yolo_box[f]], [gb])[0, 0]))
            if f in boxes:
                agree.append(float(iou_matrix([yolo_box[f]], [boxes[f]])[0, 0]))
    im, iy = np.array(iou_mask), np.array(iou_yolo)
    per_frame = []  # every segment frame: mask box vs tracklet box, and both vs the GT box when it exists
    for f in range(f0, f1 + 1):
        g = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
        row = dict(frame=f, mask_vs_yolo=None, mask_vs_gt=None, yolo_vs_gt=None)
        if f in boxes and f in yolo_box:
            row["mask_vs_yolo"] = round(float(iou_matrix([boxes[f]], [yolo_box[f]])[0, 0]), 4)
        if len(g):
            row["mask_vs_gt"] = round(float(iou_matrix([boxes[f]], [g[0, 2:6]])[0, 0]), 4) if f in boxes else 0.0
            if f in yolo_box:
                row["yolo_vs_gt"] = round(float(iou_matrix([yolo_box[f]], [g[0, 2:6]])[0, 0]), 4)
        per_frame.append(row)
    res = dict(gt_id=gid, tracklet=tid, tracklet_frames=[int(t_all[0, 0]), int(t_all[-1, 0])], frames=[f0, f1], segment_frames=n, prompt_frame=fp,
               median_box_wh=[float(np.median(t[:, 4])), float(np.median(t[:, 5]))], gt_frames=len(im),
               frames_with_mask=int(sum(f in boxes for f in range(f0, f1 + 1))), other_object_ids=sorted(other_ids),
               mask_iou_gt_mean=float(im.mean()) if len(im) else None, mask_iou_gt_ge_0_3=float((im >= 0.3).mean()) if len(im) else None,
               yolo_iou_gt_mean=float(iy.mean()) if len(iy) else None, yolo_iou_gt_ge_0_3=float((iy >= 0.3).mean()) if len(iy) else None,
               mask_vs_yolo_iou_mean=float(np.mean(agree)) if agree else None, wrong_vehicle_frames=wrong,
               start_session_s=t_session.dt, add_prompt_s=t_prompt.dt, propagate_s=t_prop.dt, fps=n / max(t_prop.dt, 1e-9),
               peak_vram_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, per_frame=per_frame)
    results.append(res)
    print(f"vehicle {gid}: frames {f0}-{f1}, mask IoU vs GT {res['mask_iou_gt_mean']:.3f} (>=0.3: {res['mask_iou_gt_ge_0_3']:.2f}), "
          f"YOLO IoU vs GT {res['yolo_iou_gt_mean']:.3f}, wrong-vehicle frames {wrong}, {res['fps']:.1f} fps", flush=True)
    figs.append((gid, folder, f0, [f for f in (f0, (f0 + f1) // 2, f1) if f in keep_masks], keep_masks, boxes, yolo_box, gt))

summary = {k: float(np.mean([r[k] for r in results if r[k] is not None])) for k in
           ("mask_iou_gt_mean", "mask_iou_gt_ge_0_3", "yolo_iou_gt_mean", "yolo_iou_gt_ge_0_3", "mask_vs_yolo_iou_mean", "fps", "propagate_s", "add_prompt_s")}
summary["peak_vram_alloc_gib"] = float(max(r["peak_vram_alloc_gib"] for r in results))
summary["wrong_vehicle_frames"] = int(sum(r["wrong_vehicle_frames"] for r in results))
save_json(dict(scen=args.scen, cam=args.cam, clip=[lo, hi],
               prompt="2 positive points (box centre, 70 % of box height) on the first frame with >= 25 % of the largest box area",
               vehicles=results, mean=summary), f"sighting_mask_{args.scen}_{args.cam}.json")
print("mean:", summary)

# figure: smallest and largest selected vehicle, prompt / middle / last frame; mask in green, GT box white, tracklet box blue
rows = []
for gid, folder, f0, fr, masks, boxes, yolo_box, _ in (figs[0], figs[-1]):
    tiles = []
    for f in fr:
        img = cv2.imread(os.path.join(folder, f"{f - f0}.jpg"))
        m = masks[f].astype(bool)
        img[m] = (0.45 * img[m] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        g = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
        for b, c in ([(g[0, 2:6], (255, 255, 255))] if len(g) else []) + ([(yolo_box[f], (255, 128, 0))] if f in yolo_box else []):
            x, y, w, h = (int(v) for v in b)
            cv2.rectangle(img, (x, y), (x + w, y + h), c, 3)
        x, y, w, h = (int(v) for v in boxes[f])
        cx, cy = x + w // 2, y + h // 2
        pad = int(max(w, h) * 1.2) + 60
        x0, y0 = max(0, cx - pad), max(0, cy - pad)
        tile = img[y0:min(img.shape[0], cy + pad), x0:min(img.shape[1], cx + pad)]
        tile = cv2.resize(tile, (360, 360))
        cv2.putText(tile, f"vehicle {gid} frame {f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(tile)
    rows.append(np.hstack(tiles + [np.zeros_like(tiles[0])] * (3 - len(tiles))))
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
cv2.imwrite(os.path.join(OUT, "figures", f"sighting_mask_{args.scen}_{args.cam}.png"), np.vstack(rows))
print("figure", os.path.join(OUT, "figures", f"sighting_mask_{args.scen}_{args.cam}.png"))
