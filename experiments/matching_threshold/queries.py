"""Photo-search query crops of one scenario, cut and embedded exactly as the S02 queries of experiments/detector_tracker_search
(its queries.py, part "q"): for every GT tracklet (the GT boxes of one vehicle in one camera), vehicle_search's crop code
(crops.extract_camera, 30 candidates, 5 % margin, longest side 512 px, JPEG quality 92) is run on the GT boxes, and the
thumbnail, the crop of the tracklet's largest GT box over all frames, is the query. The crops are embedded camera by
camera with the fine-tuned embedder (vehicle_search.embedders, fp16, batch 64).

  uv run python queries.py --scenario S05 --checkpoint <fine-tuned .pt>     # -> cache/queries/S05.npz, results/queries_S05.json
  uv run python queries.py --scenario S02 --check                          # S02 again, compared with the stored S02 queries
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import common

CANDIDATES, MARGIN, MAX_SIDE = 30, 0.05, 512


def gt_tracklets(root, scenario, cam):
    """{GT id: rows [frame, id, x, y, w, h] sorted by frame}"""
    from vehicle_search import dataset

    gt = dataset.load_gt(root, scenario, cam)
    out = {}
    for g in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == g]
        out[int(g)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--scenario", choices=("S02", "S05"), required=True)
    ap.add_argument("--checkpoint", default=None, help="fine-tuned embedder checkpoint (default: $VS_CHECKPOINT)")
    ap.add_argument("--check", action="store_true", help="S02: compare with the stored queries of experiments/detector_tracker_search")
    args = ap.parse_args()
    from vehicle_search import config, crops, dataset, embedders

    ckpt = common.checkpoint_path(args.checkpoint)
    cfg = common.build_config(ckpt)
    root = config.project_path(cfg["paths"]["dataset"])
    emb_cfg, path = embedders.resolve(cfg["embedder"])
    if emb_cfg["checkpoint_sha256"] != common.CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {emb_cfg['checkpoint_sha256']} differs from the expected {common.CHECKPOINT_SHA256}")
    cams = dataset.cameras(root, args.scenario)
    trs = {cam: gt_tracklets(root, args.scenario, cam) for cam in cams}

    t0 = time.time()
    with ProcessPoolExecutor(min(8, len(cams)), mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {cam: ex.submit(crops.extract_camera, dataset.video_path(root, args.scenario, cam), trs[cam], CANDIDATES, MARGIN, MAX_SIDE)
                for cam in cams}
        res = {cam: f.result() for cam, f in futs.items()}
    t_crops = time.time() - t0
    t0 = time.time()
    model = embedders.build(emb_cfg, path)
    t_load = time.time() - t0
    rows = {k: [] for k in ("emb", "cam", "gid", "frame", "box", "hw")}
    t_embed = 0.0
    for cam in cams:
        c = res[cam]
        sel = np.where(c["kind"] == crops.THUMBNAIL)[0]
        with ThreadPoolExecutor(8) as ex:
            ims = list(ex.map(lambda k: crops.decode_rgb(c, k), sel))
        t1 = time.time()
        rows["emb"].append(model.embed(ims))
        t_embed += time.time() - t1
        rows["cam"] += [cam] * len(sel)
        rows["gid"].append(c["tid"][sel])
        rows["frame"].append(c["frame"][sel])
        rows["box"].append(c["box"][sel])
        rows["hw"] += [im.shape[:2] for im in ims]
    out = {f"q_{k}": (np.array(v) if k in ("cam", "hw") else np.concatenate(v)) for k, v in rows.items()}
    n_tr = sum(len(t) for t in trs.values())
    missing = [f"{cam}/{g}" for cam in cams for g in trs[cam] if not ((out["q_cam"] == cam) & (out["q_gid"] == g)).any()]
    q_hw = out["q_hw"]
    summary = dict(scenario=args.scenario, cameras=cams, gt_tracklets=int(n_tr), vehicles=int(len({g for t in trs.values() for g in t})),
                   queries=int(len(out["q_gid"])), gt_tracklets_without_query_crop=missing,
                   query_crop_px=dict(longest_side_median=float(np.median(q_hw.max(1))), longest_side_min=int(q_hw.max(1).min()),
                                      longest_side_max=int(q_hw.max(1).max())),
                   crop_settings=dict(candidates=CANDIDATES, margin=MARGIN, max_side=MAX_SIDE),
                   embedder={k: v for k, v in emb_cfg.items() if k != "checkpoint"},
                   seconds=dict(crops=round(t_crops, 1), model_load=round(t_load, 1), embedding=round(t_embed, 1)))
    if args.check:
        ref = np.load(common.S02_QUERIES) if args.scenario == "S02" else None
        if ref is None:
            raise SystemExit("--check compares S02 only")
        same = all(np.array_equal(out[f"q_{k}"], ref[f"q_{k}"]) for k in ("cam", "gid", "frame", "box", "hw"))
        cos = np.sum(out["q_emb"] * ref["q_emb"], 1)
        summary["check_against_detector_tracker_search"] = dict(crops_identical=bool(same), embeddings_identical=bool(np.array_equal(out["q_emb"], ref["q_emb"])),
                                                                 embedding_max_abs_difference=float(np.abs(out["q_emb"] - ref["q_emb"]).max()),
                                                                 cosine_min=float(cos.min()))
        print(summary["check_against_detector_tracker_search"])
        print("saved", common.save_json(summary, "queries_S02_check.json"))
        return
    os.makedirs(os.path.join(common.CACHE, "queries"), exist_ok=True)
    dst = os.path.join(common.CACHE, "queries", f"{args.scenario}.npz")
    np.savez(dst, **out)
    summary["output"] = os.path.relpath(dst, common.EXP)
    print("saved", common.save_json(summary, f"queries_{args.scenario}.json"))
    print({k: v for k, v in summary.items() if k != "embedder"})


if __name__ == "__main__":
    main()
