"""Exp 1: run SAM3 or SAM3.1 (text prompt) on one clip and measure tracking quality, speed and memory.

Also used by exp3 for chunked processing: --start/--length select the clip, predictions are saved as
MOT rows [frame, id, x, y, w, h, score] (frame is 1-based, in the full video's numbering).
"""
import argparse
import os

import numpy as np
import torch

from common import (OUT, ROOT, Timer, eval_tracks_vs_gt, gpu_guard, iter_frames, load_gt,
                    mask_to_box_largest_cc, peak_rss_gib, save_json, video_path)
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="sam3.1", choices=["sam3", "sam3.1"])
ap.add_argument("--scen", default="S02")
ap.add_argument("--cam", default="c009")
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--length", type=int, default=300)
ap.add_argument("--prompt", default="car")
ap.add_argument("--batch", type=int, default=4, help="SAM3.1 batched_grounding_batch_size (default in sam3: 16)")
ap.add_argument("--max-obj", type=int, default=16, help="SAM3.1 max_num_objects (sam3 default: 16)")
ap.add_argument("--offload-state", action="store_true", help="sam3 only: keep tracker state on CPU")
ap.add_argument("--tag", default="")
ap.add_argument("--no-eval", action="store_true")
args = ap.parse_args()
gpu_guard(float(os.environ.get("GPU_FRACTION", 0.85)))

end = args.start + args.length - 1
frame_dir = os.path.join(ROOT, "cache", "frames", f"{args.scen}_{args.cam}_{args.start}_{args.length}")
if not os.path.isdir(frame_dir) or len(os.listdir(frame_dir)) < args.length:
    os.makedirs(frame_dir, exist_ok=True)
    for idx, frame in iter_frames(video_path(args.scen, args.cam), args.start, end):
        cv2.imwrite(os.path.join(frame_dir, f"{idx - args.start}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
n_frames = len(os.listdir(frame_dir))

from sam3.model_builder import build_sam3_predictor  # noqa: E402

with Timer() as t_build:
    if args.version == "sam3.1":
        predictor = build_sam3_predictor(version="sam3.1", use_fa3=False, max_num_objects=args.max_obj)
        predictor.model.batched_grounding_batch_size = args.batch
    else:
        predictor = build_sam3_predictor(version="sam3")
        # the locally patched start_session only forwards offload_state_to_cpu if this attribute exists
        predictor.offload_state_to_cpu = args.offload_state
torch.cuda.reset_peak_memory_stats()

with Timer() as t_session:
    sid = predictor.handle_request(dict(type="start_session", resource_path=frame_dir,
                                        offload_video_to_cpu=True,
                                        offload_state_to_cpu=args.offload_state))["session_id"]
with Timer() as t_prompt:
    predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=args.prompt))

rows_cc, rows_raw = [], []
H = W = None
with Timer() as t_prop:
    for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                                  propagation_direction="forward",
                                                  evict_cached_frame_outputs=True)):
        out = r["outputs"]
        f = args.start + r["frame_index"]
        if r["frame_index"] % 50 == 0:
            print(f"[progress] frame {r['frame_index']} objs={len(out['out_obj_ids'])} "
                  f"vram_alloc={torch.cuda.memory_allocated() / 1024**3:.1f}GiB", flush=True)
        masks = out["out_binary_masks"]
        if H is None and len(masks):
            H, W = masks.shape[1:]
        for oid, prob, box, m in zip(out["out_obj_ids"], out["out_probs"], out["out_boxes_xywh"], masks):
            b = mask_to_box_largest_cc(m)
            if b is not None:
                rows_cc.append([f, int(oid), *b, float(prob)])
            rows_raw.append([f, int(oid), box[0] * W, box[1] * H, box[2] * W, box[3] * H, float(prob)])
predictor.handle_request(dict(type="close_session", session_id=sid))

name = f"exp1_{args.version}_{args.scen}_{args.cam}_{args.start}_{args.length}_{args.prompt.replace(' ', '-')}{args.tag}"
os.makedirs(OUT, exist_ok=True)
pred_cc = np.array(rows_cc, float).reshape(-1, 7)
np.save(os.path.join(OUT, name + ".npy"), pred_cc)
res = dict(
    version=args.version, scen=args.scen, cam=args.cam, start=args.start, length=args.length, prompt=args.prompt,
    batch=args.batch if args.version == "sam3.1" else None,
    max_obj=args.max_obj if args.version == "sam3.1" else None,
    offload_state=args.offload_state,
    build_s=t_build.dt, start_session_s=t_session.dt, add_prompt_s=t_prompt.dt, propagate_s=t_prop.dt,
    fps=n_frames / t_prop.dt,
    peak_vram_alloc_gib=torch.cuda.max_memory_allocated() / 1024**3,
    peak_vram_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
    peak_rss_gib=peak_rss_gib(),
    n_pred_ids=int(len(np.unique(pred_cc[:, 1]))) if len(pred_cc) else 0,
    n_pred_boxes=int(len(pred_cc)),
)
if not args.no_eval:
    gt = load_gt(args.scen, args.cam)
    res["eval_cc_box"] = eval_tracks_vs_gt(pred_cc[:, :6], gt, frames=(args.start, end))
    res["eval_raw_box"] = eval_tracks_vs_gt(np.array(rows_raw, float).reshape(-1, 7)[:, :6], gt,
                                            frames=(args.start, end))
print(res)
save_json(res, name + ".json")
