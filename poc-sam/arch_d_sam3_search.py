"""Architecture D (SAM3.1-centric): text-prompted segmentation tracking ("car") with SAM3.1 on overlapping chunks of
each camera, chunk tracks stitched by IoU over the overlap, masklet boxes (largest mask component) -> tracklet
crops -> Re-ID gallery -> image query search. Pixel masks come for free, but it is ~15-20x slower than A and tracks
at most --max-obj objects at a time.

Example (one 300-frame chunk per camera; needs ~16-20 GiB VRAM):
  .venv/bin/python arch_d_sam3_search.py --scen S05 --cams c016 c017 --max-frames 300 \\
      --query cache/crops_gt/S05/c019/c019_332_308.jpg --out results/arch_demo
"""
import argparse
import gc
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import arch_lib as L
from common import iou_matrix, iter_frames, mask_to_box_largest_cc

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
L.add_common_args(ap)
g = ap.add_argument_group("architecture D")
g.add_argument("--prompt", default="car")
g.add_argument("--chunk", type=int, default=300)
g.add_argument("--overlap", type=int, default=30)
g.add_argument("--max-obj", type=int, default=32)
g.add_argument("--batch", type=int, default=2, help="SAM3.1 batched_grounding_batch_size")
g.add_argument("--crops-per-tracklet", type=int, default=5)
g.add_argument("--min-len", type=int, default=10)
args = ap.parse_args()
if args.gpu_fraction == 0.7:
    args.gpu_fraction = 0.85  # SAM3.1 needs most of the GPU
embedder = L.setup(args)


def run_chunk(predictor, cam, start, n):
    tmp = tempfile.mkdtemp(prefix="arch_d_")
    for f, frame in iter_frames(cam.path, start, start + n - 1):
        cv2.imwrite(os.path.join(tmp, f"{f - start}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sid = predictor.handle_request(dict(type="start_session", resource_path=tmp, offload_video_to_cpu=True))["session_id"]
    predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=args.prompt))
    rows = []
    for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid, propagation_direction="forward",
                                                  evict_cached_frame_outputs=True)):
        out = r["outputs"]
        for oid, prob, m in zip(out["out_obj_ids"], out["out_probs"], out["out_binary_masks"]):
            b = mask_to_box_largest_cc(m)
            if b is not None:
                rows.append([start + r["frame_index"], int(oid), *b, float(prob), 2])
    predictor.handle_request(dict(type="close_session", session_id=sid))
    shutil.rmtree(tmp, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()
    return np.array(rows, float).reshape(-1, 8)


def stitch(chunks):
    """Link local ids of consecutive chunks by Hungarian matching on mean IoU over the overlap (as exp3_stitch)."""
    out, next_gid, prev_map = [], 0, {}
    for k, (start, n, a) in enumerate(chunks):
        links = {}
        if k:
            ps, pn, pa = chunks[k - 1]
            lo, hi = start, ps + pn - 1
            A, B = pa[(pa[:, 0] >= lo) & (pa[:, 0] <= hi)], a[(a[:, 0] >= lo) & (a[:, 0] <= hi)]
            ia, ib = np.unique(A[:, 1]), np.unique(B[:, 1])
            if len(ia) and len(ib):
                s, c = np.zeros((len(ia), len(ib))), np.zeros((len(ia), len(ib)))
                for f in range(lo, hi + 1):
                    fa, fb = A[A[:, 0] == f], B[B[:, 0] == f]
                    if len(fa) and len(fb):
                        ra, rb = np.searchsorted(ia, fa[:, 1]), np.searchsorted(ib, fb[:, 1])
                        s[np.ix_(ra, rb)] += iou_matrix(fa[:, 2:6], fb[:, 2:6])
                        c[np.ix_(ra, rb)] += 1
                mean = np.where(c >= 3, s / np.maximum(c, 1), 0)
                links = {int(ib[j]): int(ia[i]) for i, j in zip(*linear_sum_assignment(-mean)) if mean[i, j] >= 0.5}
        cur = {}
        for lid in np.unique(a[:, 1]).astype(int):
            if lid in links and links[lid] in prev_map:
                cur[lid] = prev_map[links[lid]]
            else:
                cur[lid] = next_gid
                next_gid += 1
        b = a.copy()
        b[:, 1] = [cur[int(i)] for i in b[:, 1]]
        out.append(b)
        prev_map = cur
    return np.concatenate(out) if out else np.zeros((0, 8))


def build_gallery():
    from sam3.model_builder import build_sam3_predictor

    predictor = build_sam3_predictor(version="sam3.1", use_fa3=False, max_num_objects=args.max_obj)
    predictor.model.batched_grounding_batch_size = args.batch
    emb, meta, thumbs = [], [], []
    for cam in L.cameras_from_args(args):
        t0, chunks, start = time.time(), [], 1
        while start <= args.max_frames:
            n = min(args.chunk, args.max_frames - start + 1)
            chunks.append((start, n, run_chunk(predictor, cam, start, n)))
            if start + n - 1 >= args.max_frames:
                break
            start += args.chunk - args.overlap
        tracks = stitch(chunks)
        tracklets = L.filter_tracklets(tracks, cam.roi, args.min_len)
        for tid, cs in L.sample_tracklet_crops(cam, tracklets, args.crops_per_tracklet).items():
            E = L.embed_bgr(embedder, [c for _, _, c in cs])
            area = np.array([b[2] * b[3] for _, b, _ in cs])
            emb.append(L.l2n((E * (area / area.sum())[:, None]).sum(0)))
            t = tracklets[tid]
            best = int(np.argmax(area))
            meta.append(dict(cam=cam.name, track=tid, t0=cam.time(t[0, 0]), t1=cam.time(t[-1, 0]), frames=[int(t[0, 0]), int(t[-1, 0])],
                             best_frame=cs[best][0], best_box=cs[best][1]))
            thumbs.append(L.thumb(cs[best][2]))
        print(f"{cam.name}: {len(chunks)} chunk(s), {len(tracklets)} tracklets kept ({time.time() - t0:.0f}s)", flush=True)
    return np.stack(emb), meta, thumbs


path = L.cache_path(args, "D", f"{args.prompt}/{args.chunk}/{args.overlap}/{args.max_obj}/{args.batch}/{args.crops_per_tracklet}")
if os.path.exists(path) and not args.rebuild:
    G, meta, thumbs = L.load_gallery(path)
else:
    t = time.time()
    G, meta, thumbs = build_gallery()
    L.save_gallery(path, G, meta, thumbs)
    print(f"gallery: {len(meta)} tracklets built in {time.time() - t:.0f}s -> {path}")
queries = L.load_queries(args.query)
q = L.l2n(L.embed_bgr(embedder, queries).mean(0))
ranked = L.search(q, G, meta, args.topk, L.time_prior_for(args), args.confirm, args.rerank)
L.write_outputs(args, "arch_d", queries, ranked, meta, thumbs, dict(gallery_items=len(meta)))
