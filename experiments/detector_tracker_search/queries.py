"""Photo-search queries and the GT reference gallery of S02, embedded with the fine-tuned embedder of the indexes.

GT tracklet = the GT boxes of one vehicle in one camera (450 on S02). For every GT tracklet, vehicle_search's crop code
(crops.extract_camera, the code of the index builds) is run on the GT boxes:
  query        its thumbnail: the crop of the tracklet's largest GT box over all frames (5 % margin, longest side 512,
               JPEG quality 92), one per GT tracklet; identical for every combination
  reference    its candidate crops (up to 30 evenly spaced frames, same settings); evaluate.py selects the 10 largest and
               takes their area-weighted mean, as in the indexes, to give a gallery without detection or tracking errors
  protocol     up to 10 evenly spaced crops with a longest side of 320 px: the crops of the GT-tracklet evaluation of
               experiments/matching_postprocessing (query = largest of these crops, gallery = their area-weighted mean),
               used only to check that the embedder reproduces the S02 score reported there
All crops are embedded with vehicle_search.embedders (finetuned, fp16, batch 64), like the gallery crops of an index.

  uv run python queries.py --checkpoint <fine-tuned .pt>        # -> cache/queries/S02.npz, results/queries.json
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import common

CANDIDATES, MARGIN, MAX_SIDE = 30, 0.05, 512  # crop settings of the indexes (vehicle_search defaults)
PROTOCOL_K, PROTOCOL_MAX_SIDE = 10, 320  # GT crops of experiments/matching_postprocessing (extract_crops.py, --k 10)


def gt_tracklets(root, cam):
    """{GT id: rows [frame, id, x, y, w, h] sorted by frame}"""
    from vehicle_search import dataset

    gt = dataset.load_gt(root, common.SCENARIO, cam)
    out = {}
    for g in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == g]
        out[int(g)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--checkpoint", default=None, help="fine-tuned embedder checkpoint (default: $VS_CHECKPOINT)")
    args = ap.parse_args()
    from vehicle_search import config, crops, dataset, embedders

    ckpt = common.checkpoint_path(args.checkpoint)
    cfg = common.build_config(common.BASELINE, ckpt)  # the embedder section is the same for every combination
    root = config.project_path(cfg["paths"]["dataset"])
    emb_cfg, path = embedders.resolve(cfg["embedder"])
    if emb_cfg["checkpoint_sha256"] != common.CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {emb_cfg['checkpoint_sha256']} differs from the expected {common.CHECKPOINT_SHA256}")
    cams = dataset.cameras(root, common.SCENARIO)
    trs = {cam: gt_tracklets(root, cam) for cam in cams}
    dup = {cam: int(sum(len(r) - len(np.unique(r[:, 0])) for r in t.values())) for cam, t in trs.items()}

    # crops (CPU, one process per camera and crop setting)
    t0 = time.time()
    jobs = [(cam, kind) for cam in cams for kind in ("main", "protocol")]
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {j: ex.submit(crops.extract_camera, dataset.video_path(root, common.SCENARIO, j[0]), trs[j[0]],
                             CANDIDATES if j[1] == "main" else PROTOCOL_K, MARGIN, MAX_SIDE if j[1] == "main" else PROTOCOL_MAX_SIDE)
                for j in jobs}
        res = {j: f.result() for j, f in futs.items()}
    t_crops = time.time() - t0

    # embeddings (GPU)
    t0 = time.time()
    model = embedders.build(emb_cfg, path)
    t_load = time.time() - t0
    out, n_crops, t_embed = {}, 0, 0.0
    for part, kind, want in (("q", "main", crops.THUMBNAIL), ("g", "main", crops.CANDIDATE), ("p", "protocol", crops.CANDIDATE)):
        rows = {k: [] for k in ("emb", "cam", "gid", "frame", "box", "hw")}
        for cam in cams:
            c = res[(cam, kind)]
            sel = np.where(c["kind"] == want)[0]
            with ThreadPoolExecutor(8) as ex:
                ims = list(ex.map(lambda k: crops.decode_rgb(c, k), sel))
            t1 = time.time()
            rows["emb"].append(model.embed(ims))
            t_embed += time.time() - t1
            n_crops += len(ims)
            rows["cam"] += [cam] * len(sel)
            rows["gid"].append(c["tid"][sel])
            rows["frame"].append(c["frame"][sel])
            rows["box"].append(c["box"][sel])
            rows["hw"] += [im.shape[:2] for im in ims]
        for k, v in rows.items():
            out[f"{part}_{k}"] = np.array(v) if k in ("cam", "hw") else np.concatenate(v)
    os.makedirs(os.path.join(common.CACHE, "queries"), exist_ok=True)
    dst = os.path.join(common.CACHE, "queries", f"{common.SCENARIO}.npz")
    np.savez(dst, **out)

    n_tr = sum(len(t) for t in trs.values())
    missing = [f"{cam}/{g}" for cam in cams for g in trs[cam] if not ((out["q_cam"] == cam) & (out["q_gid"] == g)).any()]
    q_hw = out["q_hw"]
    summary = dict(
        scenario=common.SCENARIO, cameras=cams, gt_tracklets=int(n_tr), vehicles=int(len({g for t in trs.values() for g in t})),
        gt_boxes=int(sum(len(r) for t in trs.values() for r in t.values())), duplicate_gt_rows_per_camera=dup,
        queries=int(len(out["q_gid"])), gt_tracklets_without_query_crop=missing,
        query_crop_px=dict(longest_side_median=float(np.median(q_hw.max(1))), longest_side_min=int(q_hw.max(1).min()),
                           longest_side_max=int(q_hw.max(1).max()), share_at_max_side=float(np.mean(q_hw.max(1) == MAX_SIDE))),
        reference_candidate_crops=int(len(out["g_gid"])), protocol_crops=int(len(out["p_gid"])),
        crop_settings=dict(candidates=CANDIDATES, margin=MARGIN, max_side=MAX_SIDE, protocol_k=PROTOCOL_K, protocol_max_side=PROTOCOL_MAX_SIDE),
        embedder={k: v for k, v in emb_cfg.items() if k != "checkpoint"},
        seconds=dict(crops=round(t_crops, 1), model_load=round(t_load, 1), embedding=round(t_embed, 1)),
        crops_per_second=round(n_crops / t_embed, 1), output=os.path.relpath(dst, common.EXP))
    print("saved", common.save_json(summary, "queries.json"))
    print({k: v for k, v in summary.items() if k not in ("embedder",)})


if __name__ == "__main__":
    main()
