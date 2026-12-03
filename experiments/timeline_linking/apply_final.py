"""Single application of the selected setting to the final index of a held-out scenario (S05; README, Section 9). No
selection takes place: the linking, the group score and tau of baseline (i) are those selected on S02 under the final
scoring (README, Section 2.8: results/xcam_dba/eval.json); the index must use the matching method of that result.

  uv run python apply_final.py --index <final S05 index> --checkpoint <fine-tuned checkpoint>.pt     # -> results/s05.json

Steps (everything that can fail is checked before the index is changed, so that a failed run leaves it untouched):
  1. check the inputs: the index (one scenario, gt_labels.json), the S02 selection and its matching method, and the videos
     of the repository's dataset or --dataset against the manifest (frame count, size and frame rate of every camera);
  2. load the queries of the scenario from cache/queries/<scenario>.npz, or build them with the protocol of
     experiments/detector_tracker_search (one per GT tracklet: the crop of its largest GT box, cut by vehicle_search's crop
     code with the crop settings of the index and embedded with the embedder of the index, which needs the checkpoint and
     runs on the GPU when available) and cache them; check them against the index (embedder checksum, embedding size,
     cameras, finite values) and the GT (one query per GT tracklet);
  3. write the selected linking into the index (vehicle_search.link.write_linking; replaces an earlier linking);
  4. evaluate the linking quality and the suggestions of the selected setting and of the baselines as evaluate.py does
     (README, Section 2.5), with the threshold of the index manifest (or --threshold), and bootstrap intervals over the
     scenario's vehicles.
The index must hold a single scenario and gt_labels.json (built with --gt-labels). An existing result file is not
replaced unless --force is given, because the application is meant to happen once.
"""
import argparse
import collections
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common
import evaluate
from vehicle_search import config, crops, dataset, link, search, suggest
from vehicle_search.index import load_index


def gt_tracklets(root, scen, cam):
    """{GT id: rows [frame, id, x, y, w, h] sorted by frame} (as experiments/detector_tracker_search/queries.py)."""
    gt = dataset.load_gt(root, scen, cam)
    out = {}
    for g in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == g]
        out[int(g)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def check_dataset(idx, root):
    """The videos under `root` must be those the index was built from: frame count, size and frame rate of every camera
    as recorded in the manifest (the manifest does not record the dataset path)."""
    for c in idx.manifest["cameras"]:
        v = dataset.video_info(root, c["scenario"], c["camera"])
        want = dict(frame_count=c["frame_count"], width=c["width"], height=c["height"], fps=c["fps"])
        got = {k: v[k] for k in want}
        if got != want:
            raise SystemExit(f"{c['scenario']} {c['camera']} under {root} does not match the index (video {got}, manifest {want}); "
                             "pass the dataset the index was built from with --dataset")


def check_queries(Z, idx, root):
    """The query cache must belong to the index: the embedder's checksum, the embedding size, finite unit-length rows,
    cameras of the index, and one query per GT tracklet of the dataset. Raises SystemExit otherwise."""
    sha = idx.manifest["models"]["embedder"].get("checkpoint_sha256", "")
    need = ("q_emb", "q_cam", "q_gid", "checkpoint_sha256")
    if any(k not in Z for k in need):
        raise SystemExit(f"the query cache lacks {', '.join(k for k in need if k not in Z)}")
    if str(Z["checkpoint_sha256"]) != sha:
        raise SystemExit("the query cache was embedded with another checkpoint than the index's embedder")
    E, cams = np.asarray(Z["q_emb"]), [str(c) for c in Z["q_cam"]]
    if E.ndim != 2 or E.shape[1] != idx.manifest["embedding_dim"] or not np.isfinite(E).all() or \
            np.abs(np.linalg.norm(E, axis=1) - 1).max(initial=0) > 1e-3:
        raise SystemExit(f"the query embeddings must be finite unit-length rows of size {idx.manifest['embedding_dim']}, got {E.shape}")
    if len(cams) != len(E) or len(Z["q_gid"]) != len(E):
        raise SystemExit("the query cache holds arrays of different lengths")
    scen = idx.manifest["scenarios"][0]
    index_cams = sorted({c["camera"] for c in idx.manifest["cameras"]})
    if not set(cams) <= set(index_cams):
        raise SystemExit(f"the query cache holds cameras outside the index: {sorted(set(cams) - set(index_cams))}")
    n_gt = sum(len(gt_tracklets(root, scen, c)) for c in index_cams)
    if len(E) != n_gt:
        raise SystemExit(f"the query cache holds {len(E)} queries, the GT of {scen} {n_gt} tracklets")


def build_queries(idx, root, checkpoint, dst):
    """Query crops (largest GT box per GT tracklet) and their embeddings with the index's embedder -> dict q_emb, q_cam, q_gid."""
    from vehicle_search import embedders  # imports torch

    scen = idx.manifest["scenarios"][0]
    cams = sorted({c["camera"] for c in idx.manifest["cameras"]})
    c = idx.manifest["config"]["crops"]
    trs = {cam: gt_tracklets(root, scen, cam) for cam in cams}
    with ProcessPoolExecutor(min(8, len(cams)), mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {cam: ex.submit(crops.extract_camera, dataset.video_path(root, scen, cam), trs[cam], c["candidates"], c["margin"], c["max_side"])
                for cam in cams}
        res = {cam: f.result() for cam, f in futs.items()}
    model = embedders.load_for_index(idx.manifest, checkpoint)
    emb, qcam, qgid = [], [], []
    for cam in cams:
        r = res[cam]
        sel = np.where(r["kind"] == crops.THUMBNAIL)[0]
        emb.append(model.embed([crops.decode_rgb(r, k) for k in sel]))
        qcam += [cam] * len(sel)
        qgid.append(r["tid"][sel])
    out = dict(q_emb=np.concatenate(emb).astype(np.float32), q_cam=np.array(qcam), q_gid=np.concatenate(qgid).astype(np.int64),
               checkpoint_sha256=np.array(idx.manifest["models"]["embedder"].get("checkpoint_sha256", "")))
    n_gt = sum(len(t) for t in trs.values())
    assert len(out["q_gid"]) == n_gt, f"{n_gt - len(out['q_gid'])} GT tracklets without a query crop"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst, **out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="final index of the held-out scenario, built with --gt-labels")
    ap.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint of the index's embedder (needed to embed the queries)")
    ap.add_argument("--threshold", default="manifest", help="evaluation threshold: a number, 'none' or 'manifest' (default)")
    ap.add_argument("--queries", default=None, help="query cache (default cache/queries/<scenario>.npz; built if missing)")
    ap.add_argument("--dataset", default=None, help="CityFlowV2 root the index was built from (default: the repository's dataset/)")
    ap.add_argument("--out", default=None, help="result file (default results/<scenario>.json)")
    ap.add_argument("--force", action="store_true", help="replace an existing result file")
    args = ap.parse_args()
    t0 = time.time()
    idx = load_index(args.index)
    if len(idx.manifest["scenarios"]) != 1:
        raise SystemExit("the index must hold a single scenario")
    scen = idx.manifest["scenarios"][0]
    out = args.out or os.path.join(common.OUT, f"{scen.lower()}.json")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; the final application is meant to happen once (use --force to replace it)")
    gt_path = os.path.join(args.index, "gt_labels.json")
    if not os.path.isfile(gt_path):
        raise SystemExit("the index has no gt_labels.json; build it with --gt-labels")
    if not os.path.isfile(common.SELECTION):
        raise SystemExit(f"{os.path.relpath(common.SELECTION, common.EXP)} is missing; run evaluate.py --rerun {common.RERUNS[0][0]} first")
    s02 = json.load(open(common.SELECTION))
    chosen, tau = s02["selection"]["chosen_setting"], s02["baselines"]["threshold_timeline"]["tau"]
    if s02["matching"] != idx.manifest["matching"]:
        raise SystemExit(f"the index matches with {idx.manifest['matching']}, the S02 selection was made with {s02['matching']}")
    root = args.dataset or config.project_path(config.DEFAULTS["paths"]["dataset"])
    check_dataset(idx, root)

    # 2. queries, checked against the index and the GT
    qpath = args.queries or os.path.join(common.CACHE, "queries", f"{scen}.npz")
    sha = idx.manifest["models"]["embedder"].get("checkpoint_sha256", "")
    Z = dict(np.load(qpath)) if os.path.exists(qpath) else None
    if Z is None or str(Z.get("checkpoint_sha256", "")) != sha:
        Z = build_queries(idx, root, args.checkpoint, qpath)
    check_queries(Z, idx, root)
    Q, qcam, qgid = Z["q_emb"], [str(c) for c in Z["q_cam"]], Z["q_gid"].astype(int)
    g = link.link(idx, chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen))

    # 3. the selected linking, written into the index (the first change to the index)
    idx = link.write_linking(args.index, g, chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen), chosen["group_score"])
    print("linking written:", link.summary(idx), flush=True)

    # 4. evaluation (the functions of evaluate.py)
    labels = json.load(open(gt_path))["labels"]
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    cam = np.array([s["camera"] for s in idx.sightings])
    thr = args.threshold.lower()
    t = idx.manifest["threshold"] if thr == "manifest" else None if thr == "none" else float(thr)
    S = search.score(Q, idx)
    ncor = np.array([int(((cam != qcam[q]) & (lab == qgid[q])).sum()) for q in range(len(Q))])
    prim = ncor > 0
    vehicles = np.unique(qgid)
    W = common.bootstrap_weights(vehicles, qgid[prim])
    evaluate.D.update(idx=idx, lab=lab, cam=cam, S=S, qcam=qcam, qgid=qgid, ncor=ncor, threshold=t)
    vals = collections.defaultdict(list)
    for q in range(len(Q)):
        res = suggest.suggest(idx, S[q], top_k=common.TOP_K, threshold=t, exclude_cameras=[qcam[q]])  # the stored group score
        first, best, off = evaluate.first_and_best([s.rows for s in res.suggestions], qgid[q], ncor[q])
        for k in evaluate.FIELDS:
            vals[f"first_{k}"].append(first[k])
            vals[f"best_{k}"].append(best[k])
        vals["offered"].append(off)
    sel = {k: np.array(v) for k, v in vals.items()}
    B = evaluate.baselines(S, qcam, qgid, ncor, cam, t, (tau,))
    base = {"threshold_timeline": B[("tau", tau)], "best_per_camera": B["best_per_camera"], "first_hit": B["first_hit"]}
    result = dict(scenario=scen, index=os.path.basename(os.path.normpath(args.index)), selected_on="S02",
                  selection=os.path.relpath(common.SELECTION, common.EXP), setting=chosen,
                  name=common.name(chosen), tau=tau, threshold=t, threshold_source=thr, matching=idx.manifest["matching"],
                  queries=int(len(Q)), queries_with_correct=int(prim.sum()), vehicles=int(len(vehicles)), sightings=int(len(idx)),
                  labelled=int((lab >= 0).sum()), linking=idx.manifest["linking"], linking_summary=link.summary(idx),
                  linking_quality=evaluate.linking_quality(idx.groups), selected=evaluate.summary(sel, prim, W),
                  baselines={n: evaluate.summary(v, prim, W) for n, v in base.items()},
                  comparison={n: {k: evaluate.diff(sel[k][prim], v[k][prim], W) for k in ("first_f1", "first_p", "first_r", "first_maj", "best_f1", "best_maj")}
                              for n, v in base.items()},
                  seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print("saved", out)
    print({k: round(v, 4) for k, v in result["selected"].items() if isinstance(v, float) and not k.endswith("_ci")})


if __name__ == "__main__":
    main()
