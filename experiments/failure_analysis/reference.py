"""The S05 query embeddings re-created and checked, and the reference gallery of GT tracklets (README, Sections 2.3 and 2.4).

For every GT tracklet of S05 (the GT boxes of one vehicle in one camera), vehicle_search's crop code is run on the GT boxes
with the crop settings of the index (crops.extract_camera: up to 30 evenly spaced candidates, 5 % margin, longest side
512 px, JPEG quality 92), exactly as experiments/matching_threshold/queries.py does:
  query      the thumbnail (the crop of the tracklet's largest GT box), embedded camera by camera as in that script; all
             1,779 embeddings are compared with cache/queries/S05.npz, the embeddings of the S05 evaluation (copied by
             prepare.py); without that file, the re-created embeddings are written there
  reference  the 10 largest candidate crops of the tracklet, embedded, and their area-weighted mean (crops.select and
             crops.aggregate, as in the index and in the GT reference of experiments/detector_tracker_search): one gallery
             entry per GT tracklet
Two steps, so that the CPU part does not hold the GPU:
  uv run python reference.py crops                                   # CPU -> cache/reference/crops_S05.npz
  uv run python reference.py embed --checkpoint <fine-tuned .pt>     # GPU -> cache/reference/S05.npz, results/reference.json
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import common

CANDIDATES, MARGIN, MAX_SIDE, K = 30, 0.05, 512, 10
CROPS = os.path.join(common.CACHE, "reference", "crops_S05.npz")
REF = os.path.join(common.CACHE, "reference", "S05.npz")


def gt_tracklets(root, cam):
    """{GT id: rows [frame, id, x, y, w, h] sorted by frame} (queries.py of experiments/matching_threshold)"""
    gt = common.gt_rows(root, cam)
    out = {}
    for g in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == g]
        out[int(g)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def keep_needed(c):
    """Thumbnails and, per GT tracklet, the K largest candidates (crops.select over the candidates in frame order)."""
    from vehicle_search import crops

    keep = np.zeros(len(c["tid"]), bool)
    keep[c["kind"] == crops.THUMBNAIL] = True
    for t in np.unique(c["tid"]):
        i = np.flatnonzero((c["tid"] == t) & (c["kind"] == crops.CANDIDATE))
        i = i[np.argsort(c["frame"][i], kind="stable")]
        keep[i[crops.select(c["box"][i, 2] * c["box"][i, 3], "largest", K)]] = True
    jp = [crops.jpeg_bytes(c, k) for k in np.flatnonzero(keep)]
    return dict(tid=c["tid"][keep], kind=c["kind"][keep], frame=c["frame"][keep], box=c["box"][keep],
                jpeg=np.frombuffer(b"".join(jp), np.uint8), offsets=np.r_[0, np.cumsum([len(x) for x in jp])].astype(np.int64))


def crops_job(args):
    from vehicle_search import crops, dataset

    root, cam = args
    c = crops.extract_camera(dataset.video_path(root, common.SCENARIO, cam), gt_tracklets(root, cam), CANDIDATES, MARGIN, MAX_SIDE)
    return cam, keep_needed(c), int((c["kind"] == crops.CANDIDATE).sum())


def step_crops(workers):
    from vehicle_search import dataset

    root = common.dataset_root()
    cams = dataset.cameras(root, common.SCENARIO)
    t0 = time.time()
    out, n_cand = {}, {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for cam, c, n in ex.map(crops_job, [(root, cam) for cam in cams]):
            for k, v in c.items():
                out[f"{cam}_{k}"] = v
            n_cand[cam] = n
            print(cam, len(c["tid"]), "crops kept of", n, "candidates", flush=True)
    os.makedirs(os.path.dirname(CROPS), exist_ok=True)
    np.savez(CROPS, cameras=np.array(cams), candidates=np.array([n_cand[c] for c in cams]), seconds=time.time() - t0, **out)
    print(f"saved {CROPS} ({time.time() - t0:.0f} s)")


def step_embed(checkpoint):
    from vehicle_search import crops, embedders

    cfg = {"name": "finetuned", "checkpoint": common_checkpoint(checkpoint)}
    from vehicle_search import config

    full = config.load_config(os.path.join(config.PROJECT, "configs", "default.toml"), overrides={"embedder": cfg})
    emb_cfg, path = embedders.resolve(full["embedder"])
    if emb_cfg["checkpoint_sha256"] != common.CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {emb_cfg['checkpoint_sha256']} differs from the expected {common.CHECKPOINT_SHA256}")
    Z = np.load(CROPS)
    cams = [str(c) for c in Z["cameras"]]
    model = embedders.build(emb_cfg, path)
    t0 = time.time()
    q = {k: [] for k in ("emb", "cam", "gid", "frame", "box", "hw")}
    ref_emb, ref_cam, ref_gid, ref_n = [], [], [], []
    n_crops = 0
    for cam in cams:
        c = {k: Z[f"{cam}_{k}"] for k in ("tid", "kind", "frame", "box", "jpeg", "offsets")}
        # queries: the thumbnails of the camera in one call, as queries.py of experiments/matching_threshold
        sel = np.flatnonzero(c["kind"] == crops.THUMBNAIL)
        with ThreadPoolExecutor(8) as ex:
            ims = list(ex.map(lambda k: crops.decode_rgb(c, k), sel))
        q["emb"].append(model.embed(ims))
        q["cam"] += [cam] * len(sel)
        q["gid"].append(c["tid"][sel])
        q["frame"].append(c["frame"][sel])
        q["box"].append(c["box"][sel])
        q["hw"] += [im.shape[:2] for im in ims]
        # reference: the K largest candidates of every GT tracklet, area-weighted mean
        cand = np.flatnonzero(c["kind"] == crops.CANDIDATE)
        with ThreadPoolExecutor(8) as ex:
            ims = list(ex.map(lambda k: crops.decode_rgb(c, k), cand))
        E = model.embed(ims)
        n_crops += len(sel) + len(cand)
        for t in np.unique(c["tid"][cand]):
            j = np.flatnonzero(c["tid"][cand] == t)
            j = j[np.argsort(c["frame"][cand][j], kind="stable")]
            area = c["box"][cand][j, 2] * c["box"][cand][j, 3]
            assert len(j) <= K
            ref_emb.append(crops.aggregate(E[j], area, "area"))
            ref_cam.append(cam)
            ref_gid.append(int(t))
            ref_n.append(len(j))
        print(cam, "embedded", flush=True)
    t_embed = time.time() - t0
    new = {f"q_{k}": (np.array(v) if k in ("cam", "hw") else np.concatenate(v)) for k, v in q.items()}
    if os.path.isfile(common.QUERIES):
        old = np.load(common.QUERIES)
        same = {k: bool(np.array_equal(new[f"q_{k}"], old[f"q_{k}"])) for k in ("cam", "gid", "frame", "box", "hw", "emb")}
        cos = np.sum(new["q_emb"].astype(np.float64) * old["q_emb"], 1)
        check = dict(queries=int(len(new["q_gid"])), identical=same, embedding_max_abs_difference=float(np.abs(new["q_emb"] - old["q_emb"]).max()),
                     cosine_min=float(cos.min()))
    else:  # no earlier embeddings (prepare.py found none): the re-created ones become the query cache
        os.makedirs(os.path.dirname(common.QUERIES), exist_ok=True)
        np.savez(common.QUERIES, **new)
        check = dict(queries=int(len(new["q_gid"])), identical=None, note="no earlier query embeddings; these were written to the query cache")
    np.savez(REF, r_emb=np.array(ref_emb, np.float32), r_cam=np.array(ref_cam), r_gid=np.array(ref_gid), r_crops=np.array(ref_n))
    summary = dict(gt_tracklets=len(ref_gid), candidate_crops=int(Z["candidates"].sum()), crops_embedded=n_crops,
                   reference_crops_per_tracklet=dict(min=int(min(ref_n)), median=float(np.median(ref_n)), max=int(max(ref_n))),
                   query_check=check,
                   crop_settings=dict(candidates=CANDIDATES, margin=MARGIN, max_side=MAX_SIDE, largest=K, aggregation="area"),
                   embedder={k: v for k, v in emb_cfg.items() if k != "checkpoint"},
                   seconds=dict(crops=round(float(Z["seconds"]), 1), embedding=round(t_embed, 1)))
    print("saved", common.save_json(summary, "reference.json"))
    print(summary["query_check"])


def common_checkpoint(arg):
    path = arg or os.environ.get("VS_CHECKPOINT")
    if not path or not os.path.isfile(path):
        raise SystemExit("pass the fine-tuned checkpoint with --checkpoint or the environment variable VS_CHECKPOINT")
    return os.path.abspath(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("step", choices=("crops", "embed"))
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    step_crops(args.workers) if args.step == "crops" else step_embed(args.checkpoint)


if __name__ == "__main__":
    main()
