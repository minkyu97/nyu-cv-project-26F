"""SAM3 / SAM3.1 helpers shared by the SAM PoC scripts: predictor construction, frame folders and text-prompt tracking.

Settings that keep memory bounded on a 24 GB GPU (found in earlier tests and kept here):
  * frames are read from a JPEG folder: the sam3 video loader turns a whole video into float32 in RAM otherwise
  * offload_video_to_cpu=True at session start, evict_cached_frame_outputs=True during propagation
  * SAM3.1: max_num_objects 32 and batched_grounding_batch_size 2 (the default 16 objects misses vehicles that enter later)
  * boxes are taken from the largest connected component of each mask (SAM's own boxes include stray mask pixels)
"""
import inspect
import os

import cv2
import numpy as np

from common import CACHE, Timer, iter_frames, mask_to_box_largest_cc


def _drop_unsupported_kwargs(fn):
    """Wrap fn so that keyword arguments it does not declare are dropped instead of raising TypeError."""
    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn

    def wrapped(*args, **kwargs):
        return fn(*args, **{k: v for k, v in kwargs.items() if k in params})
    return wrapped


def build_sam(version="sam3.1", max_obj=32, batch=2):
    """SAM3 ("sam3") or SAM3.1 ("sam3.1") video predictor.

    sam3 commit f1647e8: the predictor's start_session always passes offload_state_to_cpu to model.init_state, which
    SAM3.1 (multiplex model) does not accept. The argument is dropped at run time instead of patching the installed
    package."""
    from sam3.model_builder import build_sam3_predictor

    if version == "sam3.1":
        predictor = build_sam3_predictor(version="sam3.1", use_fa3=False, max_num_objects=max_obj)
        predictor.model.batched_grounding_batch_size = batch
    elif version == "sam3":
        predictor = build_sam3_predictor(version="sam3")
    else:
        raise ValueError(version)
    predictor.model.init_state = _drop_unsupported_kwargs(predictor.model.init_state)
    return predictor


def frame_folder(video, start, length, name):
    """JPEG folder "<0-based index>.jpg" of frames [start, start + length) of a video (the input format of sam3);
    cached in cache/frames/<name>_<start>_<length>. -> (folder, number of frames, (H, W))"""
    d = os.path.join(CACHE, "frames", f"{name}_{start}_{length}")
    if not os.path.isdir(d) or len(os.listdir(d)) < length:
        os.makedirs(d, exist_ok=True)
        for idx, frame in iter_frames(video, start, start + length - 1):
            cv2.imwrite(os.path.join(d, f"{idx - start}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    n = len([f for f in os.listdir(d) if f.endswith(".jpg")])
    H, W = cv2.imread(os.path.join(d, "0.jpg")).shape[:2]
    return d, n, (H, W)


def track_text(predictor, folder, start, prompt, progress_every=50):
    """Text-prompted segmentation tracking over a frame folder (prompt on its first frame, forward propagation).

    Returns (rows, raw_rows, stats):
      rows      [frame (1-based, video numbering), obj id, x, y, w, h, prob] with boxes from the largest mask component
      raw_rows  the same with SAM's own boxes (for comparison)
      stats     timings (s), propagation fps, peak VRAM (GiB), VRAM after each frame (GiB)"""
    import torch

    torch.cuda.reset_peak_memory_stats()
    with Timer() as t_session:
        sid = predictor.handle_request(dict(type="start_session", resource_path=folder, offload_video_to_cpu=True))["session_id"]
    with Timer() as t_prompt:
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
    rows, raw, vram = [], [], []
    n, oom_at, error = 0, None, None
    with Timer() as t_prop:
        try:
            for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid, propagation_direction="forward",
                                                          evict_cached_frame_outputs=True)):
                out, fi = r["outputs"], r["frame_index"]
                masks = out["out_binary_masks"]
                H, W = masks.shape[1:] if len(masks) else (1, 1)
                for oid, prob, box, m in zip(out["out_obj_ids"], out["out_probs"], out["out_boxes_xywh"], masks):
                    b = mask_to_box_largest_cc(m)
                    if b is not None:
                        rows.append([start + fi, int(oid), *b, float(prob)])
                    raw.append([start + fi, int(oid), box[0] * W, box[1] * H, box[2] * W, box[3] * H, float(prob)])
                vram.append(torch.cuda.memory_allocated() / 2**30)
                n += 1
                if progress_every and fi % progress_every == 0:
                    print(f"  frame {fi}: {len(out['out_obj_ids'])} objects, VRAM {vram[-1]:.1f} GiB", flush=True)
        except torch.OutOfMemoryError:  # keep what was tracked so far and report where memory ran out
            oom_at = n
            print(f"  out of GPU memory after {n} frames", flush=True)
        except RuntimeError as e:  # internal sam3 errors (seen on S05 c022 and c034): keep the frames tracked so far
            error = f"{type(e).__name__}: {e}"
            print(f"  propagation failed after {n} frames: {error}", flush=True)
    try:
        predictor.handle_request(dict(type="close_session", session_id=sid))
    finally:
        torch.cuda.empty_cache()
    stats = dict(start_session_s=t_session.dt, add_prompt_s=t_prompt.dt, propagate_s=t_prop.dt, frames=n, oom_after_frames=oom_at,
                 error=error,
                 fps=n / max(t_prop.dt, 1e-9), peak_vram_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                 peak_vram_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, vram_per_frame_gib=[round(v, 3) for v in vram])
    return np.array(rows, float).reshape(-1, 7), np.array(raw, float).reshape(-1, 7), stats
