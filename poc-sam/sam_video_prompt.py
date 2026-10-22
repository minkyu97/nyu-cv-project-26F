"""SAM3 / SAM3.1 text-prompted video test (replaces the former sam_test.ipynb): segment + track every object matching a
text prompt in a clip, save the detections (JSON) and an annotated video with boxes.

Settings follow REPORT.md §7.5: frames are read from a JPEG folder (the sam3 cv2 video loader converts the whole video
to float32 in RAM and crashed WSL), offload_video_to_cpu, evict_cached_frame_outputs, max_num_objects 32 /
batched_grounding_batch_size 2 for SAM3.1, boxes from the largest connected component of each mask, and a VRAM cap so
that an OOM raises inside PyTorch instead of spilling into Windows shared memory.

Examples (from poc-sam/; ~16-20 GB VRAM for SAM3.1 with 32 objects):
  ./run_safe.sh 18G logs/sam_prompt.log .venv/bin/python sam_video_prompt.py --scen S06 --cam c041 --prompt "red car" --frames 300
  .venv/bin/python sam_video_prompt.py --video /path/to/clip.mp4 --prompt "white truck" --start 1 --frames 150
  .venv/bin/python sam_video_prompt.py --scen S02 --cam c009 --prompt car --version sam3 --frames 90   # SAM3 (3.0): <= ~110 frames
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from common import ROOT, gpu_guard, iter_frames, mask_to_box_largest_cc, video_path

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--video", help="any video file")
src.add_argument("--scen", help="CityFlowV2 scenario (with --cam), e.g. S06")
ap.add_argument("--cam", help="camera of --scen, e.g. c041")
ap.add_argument("--prompt", default="car", help='text prompt, e.g. "red car"')
ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
ap.add_argument("--frames", type=int, default=300, help="number of frames (SAM3.1: chunks of <= 300 recommended)")
ap.add_argument("--version", default="sam3.1", choices=["sam3.1", "sam3"])
ap.add_argument("--max-obj", type=int, default=32, help="SAM3.1 max_num_objects (sam3 default 16 misses new vehicles)")
ap.add_argument("--batch", type=int, default=2, help="SAM3.1 batched_grounding_batch_size")
ap.add_argument("--gpu-fraction", type=float, default=0.85)
ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
args = ap.parse_args()
if args.scen and not args.cam:
    ap.error("--scen needs --cam")
gpu_guard(args.gpu_fraction)

# 1) frames -> JPEG folder "<0-based index>.jpg" (the format sam3 expects), cached for reuse
path = args.video or video_path(args.scen, args.cam)
stem = os.path.splitext(os.path.basename(args.video))[0] if args.video else f"{args.scen}_{args.cam}"
frame_dir = os.path.join(ROOT, "cache", "frames", f"{stem}_{args.start}_{args.frames}")
if not os.path.isdir(frame_dir) or len(os.listdir(frame_dir)) < args.frames:
    os.makedirs(frame_dir, exist_ok=True)
    for idx, frame in iter_frames(path, args.start, args.start + args.frames - 1):
        cv2.imwrite(os.path.join(frame_dir, f"{idx - args.start}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
n_frames = len(os.listdir(frame_dir))
H, W = cv2.imread(os.path.join(frame_dir, "0.jpg")).shape[:2]
print(f"{n_frames} frames ({W}x{H}) in {frame_dir}", flush=True)

# 2) predictor, session, prompt
from sam3.model_builder import build_sam3_predictor  # noqa: E402

t0 = time.time()
if args.version == "sam3.1":
    predictor = build_sam3_predictor(version="sam3.1", use_fa3=False, max_num_objects=args.max_obj)
    predictor.model.batched_grounding_batch_size = args.batch
else:
    predictor = build_sam3_predictor(version="sam3")
t_build = time.time() - t0
torch.cuda.reset_peak_memory_stats()
sid = predictor.handle_request(dict(type="start_session", resource_path=frame_dir, offload_video_to_cpu=True))["session_id"]
predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=args.prompt))

# 3) propagate; keep boxes only (masks are > 1 MB per object and frame)
detections, t1 = {}, time.time()
for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid, propagation_direction="forward",
                                              evict_cached_frame_outputs=True)):
    out, fi = r["outputs"], r["frame_index"]
    objs = []
    for oid, prob, m in zip(out["out_obj_ids"], out["out_probs"], out["out_binary_masks"]):
        b = mask_to_box_largest_cc(m)
        if b is not None:
            objs.append(dict(obj_id=int(oid), prob=round(float(prob), 4), box_xywh=[round(v, 1) for v in b]))
    if objs:
        detections[args.start + fi] = objs
    if fi % 50 == 0:
        print(f"  frame {fi}: {len(objs)} objects, VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
t_prop = time.time() - t1
predictor.handle_request(dict(type="close_session", session_id=sid))

# 4) outputs: detections JSON + annotated video
os.makedirs(args.out, exist_ok=True)
name = f"{stem}_{args.start}_{args.frames}_{args.version}_{args.prompt.replace(' ', '_')}"
ids = sorted({o["obj_id"] for objs in detections.values() for o in objs})
summary = dict(source=path, prompt=args.prompt, version=args.version, start=args.start, frames=n_frames, max_obj=args.max_obj,
               batch=args.batch, frames_with_detections=len(detections), objects=len(ids), build_s=round(t_build, 1),
               propagate_fps=round(n_frames / t_prop, 2), peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
json.dump(dict(summary=summary, detections=detections), open(os.path.join(args.out, name + ".json"), "w"), indent=1)

palette = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # BGR
fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 10.0
video = os.path.join(args.out, name + ".mp4")
writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
if not writer.isOpened():  # pip opencv has no H.264 encoder: fall back to MPEG-4 part 2 (plays in VLC / most players)
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for fi in range(n_frames):
    frame = cv2.imread(os.path.join(frame_dir, f"{fi}.jpg"))
    for o in detections.get(args.start + fi, []):
        x, y, w, h = (int(v) for v in o["box_xywh"])
        c = palette[o["obj_id"] % len(palette)]
        cv2.rectangle(frame, (x, y), (x + w, y + h), c, 2)
        cv2.putText(frame, f"#{o['obj_id']} {o['prob']:.2f}", (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    writer.write(frame)
writer.release()
print(json.dumps(summary, indent=1))
print("saved:", os.path.join(args.out, name + ".json"), video)
