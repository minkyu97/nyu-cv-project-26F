"""Test 3: photo search over a sighting gallery built from SAM3.1 tracks (D) versus YOLO26x + ByteTrack tracks (A).

Both galleries use the same steps after tracking: tracklet filter (length, ROI, parked vehicles) -> 5 crops per tracklet
-> generic SigLIP2-B embedding (no Re-ID training) -> box-area weighted mean. Queries are GT vehicles seen by two or more
of the cameras within the processed frames: the crop of the vehicle's largest GT box, searched against the other cameras.

Metrics per gallery: R1 (top result is the query vehicle), R5, camera recall@10 (share of the vehicle's other cameras
found by a correct sighting in the top 10), coverage (share of those cameras that hold a correct sighting at all, an upper
bound set by detection and tracking), gallery size, GT-linked share, tracking / embedding time and peak VRAM.

SAM3.1 runs once per camera in its own process (sam_clip.py), so GPU memory is fully released between cameras; a camera on
which SAM3.1 runs out of memory keeps the frames tracked until then (reported per camera).

  .venv/bin/python gallery_search.py --scen S05 --cams c016 c017 c018 c020 c021 --frames 300
"""
import argparse
import collections
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from common import CACHE, OUT, ROOT, Timer, gpu_guard, gt_labels, iter_frames, load_gt, load_roi, save_json, video_path
from tracklets import crop, filter_tracklets, load_yolo, siglip2_embedder, tracklet_embeddings, yolo_track

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S05")
ap.add_argument("--cams", nargs="+", default=["c016", "c017", "c018", "c020", "c021"])
ap.add_argument("--frames", type=int, default=300, help="frames 1..N of every camera (one SAM3.1 chunk)")
ap.add_argument("--max-obj", type=int, default=32)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--topk", type=int, default=10)
ap.add_argument("--gpu-fraction", type=float, default=0.85)
ap.add_argument("--reuse-sam", action="store_true", help="skip SAM3.1 for cameras whose sam_clip result already exists")
args = ap.parse_args()
gpu_guard(args.gpu_fraction)
import torch  # noqa: E402

N = args.frames
tdir = os.path.join(CACHE, "tracks")
os.makedirs(tdir, exist_ok=True)


def tracks_path(src, cam):
    return os.path.join(tdir, f"gallery_{src}_{args.scen}_{cam}_1_{N}.npy")


def sam_name(cam):
    return f"gallery_sam_{args.scen}_{cam}_1_{N}"


# ── 1) tracking: YOLO for all cameras in this process, then SAM3.1 per camera in its own process ───────────────
cost, sam_runs, yolo_frames = collections.defaultdict(dict), {}, {}
torch.cuda.reset_peak_memory_stats()
yolo = load_yolo()
for cam in args.cams:
    rows, st = yolo_track(yolo, video_path(args.scen, cam), 1, N)
    np.save(tracks_path("yolo", cam), rows)
    cost["A_yolo"][cam] = st["seconds"]
    yolo_frames[cam] = st["frames"]
cost["A_yolo"]["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
del yolo
torch.cuda.empty_cache()
for cam in args.cams:
    cmd = [sys.executable, os.path.join(ROOT, "sam_clip.py"), "--version", "sam3.1", "--max-obj", str(args.max_obj), "--batch", str(args.batch),
           "--scen", args.scen, "--cam", cam, "--start", "1", "--length", str(N), "--name", sam_name(cam), "--gpu-fraction", str(args.gpu_fraction)]
    rpath = os.path.join(OUT, f"sam_clip_{sam_name(cam)}.json")
    if not (args.reuse_sam and os.path.exists(rpath)):
        print("running", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True)
    r = json.load(open(rpath))
    rows = np.load(os.path.join(tdir, sam_name(cam) + ".npy"))
    np.save(tracks_path("sam", cam), rows)
    cost["D_sam"][cam] = r["add_prompt_s"] + r["propagate_s"]
    sam_runs[cam] = dict(frames=r["frames"], oom_after_frames=r.get("oom_after_frames"), error=r.get("error"), fps=r["fps"], build_s=r["build_s"],
                         peak_vram_gib=r["peak_vram_alloc_gib"], ids=r["ids"], recall=r["eval"][f"1-{N}"]["largest_component_box"]["recall"],
                         idf1=r["eval"][f"1-{N}"]["largest_component_box"]["idf1"])
cost["D_sam"]["peak_vram_gib"] = max(v["peak_vram_gib"] for v in sam_runs.values())
cost["D_sam"]["build_s"] = float(np.mean([v["build_s"] for v in sam_runs.values()]))

# ── 2) galleries ────────────────────────────────────────────────────────────────────────────────────────────────
embed = siglip2_embedder()
gt = {cam: (lambda g: g[g[:, 0] <= N])(load_gt(args.scen, cam)) for cam in args.cams}
gal = {}
for src in ("yolo", "sam"):
    key = "A_yolo" if src == "yolo" else "D_sam"
    G, meta = [], []
    with Timer() as t:
        for cam in args.cams:
            tr = filter_tracklets(np.load(tracks_path(src, cam)), load_roi(args.scen, cam))
            lab = gt_labels(tr, gt[cam])
            tids, E, _ = tracklet_embeddings(video_path(args.scen, cam), tr, embed)
            if not tids:  # no tracklet left in this camera (e.g. a SAM run that stopped after a few frames)
                continue
            G.append(E)
            meta += [dict(cam=cam, tid=tid, gt=lab[tid], frames=[int(tr[tid][0, 0]), int(tr[tid][-1, 0])]) for tid in tids]
    cost[key]["embed_s"] = t.dt
    if not G:
        sys.exit(f"no tracklet in any camera of the {src} gallery; nothing to search")
    gal[src] = (np.concatenate(G), meta)
    print(f"gallery {src}: {len(meta)} sightings, {np.mean([m['gt'] >= 0 for m in meta]):.2f} linked to a GT vehicle", flush=True)

# ── 3) queries: GT vehicles seen by >= 2 of the cameras; crop of the largest GT box ───────────────────────────────
cams_of, best = collections.defaultdict(set), {}
for cam in args.cams:
    for r in gt[cam]:
        g = int(r[1])
        cams_of[g].add(cam)
        if r[4] * r[5] > best.get(g, (0,))[0]:
            best[g] = (r[4] * r[5], cam, int(r[0]), r[2:6])
qids = sorted(g for g in cams_of if len(cams_of[g]) >= 2)
need = collections.defaultdict(list)
for g in qids:
    need[(best[g][1], best[g][2])].append(g)
qcrop = {}
for cam in args.cams:
    frames = sorted(f for c, f in need if c == cam)
    if frames:
        for f, img in iter_frames(video_path(args.scen, cam), min(frames), max(frames)):
            for g in need.get((cam, f), []):
                qcrop[g] = crop(img, best[g][3])
Q = embed([qcrop[g] for g in qids])

# ── 4) search ───────────────────────────────────────────────────────────────────────────────────────────────────
res = dict(scen=args.scen, cams=args.cams, frames=N, queries=len(qids), reid="google/siglip2-base-patch16-256 (generic, no training)",
           sam=dict(version="sam3.1", max_obj=args.max_obj, batch=args.batch, prompt="car", per_camera=sam_runs), galleries={})
for src, (G, meta) in gal.items():
    key = "A_yolo" if src == "yolo" else "D_sam"
    cam_arr, gid_arr = np.array([m["cam"] for m in meta]), np.array([m["gt"] for m in meta])
    r1, r5, crec, cov, per = [], [], [], [], []
    for qi, g in enumerate(qids):
        qcam = best[g][1]
        others = cams_of[g] - {qcam}
        idx = np.where(cam_arr != qcam)[0]
        order = idx[np.argsort(-(G[idx] @ Q[qi]))]
        hit = gid_arr[order] == g
        r1.append(bool(hit[:1].any()))
        r5.append(bool(hit[:5].any()))
        found = set(cam_arr[order[: args.topk]][hit[: args.topk]]) & others
        reach = set(cam_arr[(gid_arr == g)]) & others
        crec.append(len(found) / len(others))
        cov.append(len(reach) / len(others))
        per.append(dict(gt=g, query_cam=qcam, other_cams=len(others), found_top10=len(found), reachable=len(reach)))
    total_track = sum(v for c, v in cost[key].items() if c in args.cams)
    # count the frames actually processed: SAM runs can stop early (out of memory, internal error)
    frames_done = sum((sam_runs[c]["frames"] if src == "sam" else yolo_frames[c]) for c in args.cams)
    res["galleries"][key] = dict(sightings=len(meta), gt_linked=float(np.mean(gid_arr >= 0)), R1=float(np.mean(r1)), R5=float(np.mean(r5)),
                                 camera_recall_at_10=float(np.mean(crec)), coverage=float(np.mean(cov)),
                                 tracking_s_total=total_track, frames_processed=frames_done, tracking_fps=frames_done / total_track,
                                 embed_s=cost[key]["embed_s"], peak_vram_gib=cost[key]["peak_vram_gib"],
                                 model_load_s_per_process=cost[key].get("build_s"), per_camera_tracking_s={c: cost[key][c] for c in args.cams}, per_query=per)
    g_ = res["galleries"][key]
    print(f"{key}: R1 {g_['R1']:.3f} R5 {g_['R5']:.3f} camera recall@10 {g_['camera_recall_at_10']:.3f} coverage {g_['coverage']:.3f} "
          f"| {g_['sightings']} sightings, tracking {g_['tracking_s_total']:.0f} s ({g_['tracking_fps']:.1f} fps)")
print("saved", save_json(res, f"gallery_search_{args.scen}_{len(args.cams)}cams_{N}.json"))
