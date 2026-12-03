"""Diagnostics on S05 added after its single evaluation (results/s05.json); they select, tune and change nothing. CPU only.

  cosine     the same protocol with cosine similarity, to show what the frozen method changes on S05 (paired differences,
             bootstrap over the S05 vehicles)
  own camera removed  the frozen method with the query's own camera removed from the gallery before its offline part
             (the analysis of Section 4.2 on S02): decision scores, AUROC, and the rates at the frozen threshold

  uv run python s05_diagnostics.py --index <S05 index built with the selection>     # -> results/s05_diagnostics.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "3"

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402
import evaluate  # noqa: E402
import matching  # noqa: E402
import threshold  # noqa: E402
from vehicle_search import config, dataset  # noqa: E402
from vehicle_search.index import load_index  # noqa: E402

D = {}


def load(index_path):
    idx = load_index(index_path)
    labels = json.load(open(os.path.join(index_path, "gt_labels.json")))["labels"]
    Z = np.load(os.path.join(common.CACHE, "queries", "S05.npz"))
    root = config.project_path(config.DEFAULTS["paths"]["dataset"])
    cams = dataset.cameras(root, "S05")
    gt_tracklets = sorted({(cm, int(g)) for cm in cams for g in np.unique(dataset.load_gt(root, "S05", cm)[:, 1])})
    cams_of = collections.defaultdict(set)
    for cm, g in gt_tracklets:
        cams_of[g].add(cm)
    D.update(G=idx.embeddings, cam=np.array([s["camera"] for s in idx.sightings]), lab=np.array([labels[s["sighting_id"]] for s in idx.sightings]),
             Q=Z["q_emb"], qcam=Z["q_cam"], qgid=Z["q_gid"], vehicles=np.array(sorted({g for _, g in gt_tracklets})),
             n_other=np.array([len(cams_of[int(g)] - {c}) for c, g in zip(Z["q_cam"], Z["q_gid"])]))


def own_camera_job(args):
    """Per-query values of the queries of camera c, the own camera removed from the gallery before the offline part."""
    c, m, params = args
    G, cam, lab, Q, qcam, qgid = D["G"], D["cam"], D["lab"], D["Q"], D["qcam"], D["qgid"]
    k = cam != c
    st = matching.prepare(m, G[k], cam[k], params)
    out = {}
    for i in np.flatnonzero(qcam == c):
        x = evaluate.query_metrics(matching.score(m, Q[i], st), qcam[i], qgid[i], D["n_other"][i], cam[k], lab[k])
        absent = np.nan
        if x[5]:
            kk = k & (lab != qgid[i])
            absent = matching.score(m, Q[i], matching.prepare(m, G[kk], cam[kk], params)).max()
        out[int(i)] = (*x, absent)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    load(args.index)
    sel = common.load_json("selection.json")
    m, params, t = sel["matching"]["method"], sel["matching"]["params"], sel["threshold"]["value"]
    pq = common.load_json("per_query_s05.json")
    frozen = {k: np.array(pq[k], float) for k in ("ap", "A", "r1", "r5", "best", "absent")}
    G, cam, lab, Q, qcam, qgid = D["G"], D["cam"], D["lab"], D["Q"], D["qcam"], D["qgid"]
    present = ~np.isnan(frozen["absent"])
    counts = np.random.default_rng(0).multinomial(len(D["vehicles"]), np.full(len(D["vehicles"]), 1.0 / len(D["vehicles"])),
                                                   size=evaluate.BOOT).astype(np.float64)
    vpos = {int(v): i for i, v in enumerate(D["vehicles"])}
    W = counts[:, [vpos[int(g)] for g in qgid]]
    Wp = W[:, present]
    out = dict(added_after_the_s05_evaluation=True, note="diagnostics; they select, tune and change nothing", method=m, params=params, threshold=t)

    # cosine, same protocol
    st = matching.prepare("cosine", G, cam, {})
    rows = [evaluate.query_metrics(matching.score("cosine", Q[i], st), qcam[i], qgid[i], D["n_other"][i], cam, lab) for i in range(len(Q))]
    r = {k: np.array([x[j] for x in rows]) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has"))}
    r["absent"] = np.full(len(Q), np.nan)
    for i in np.flatnonzero(present):
        keep = (lab != qgid[i]) & (cam != qcam[i])
        r["absent"][i] = matching.score("cosine", Q[i], st)[keep].max()
    assert (r["has"].astype(bool) == present).all()
    f, ff = threshold.rates(r["best"][present], r["absent"][present], t)
    t_raw, _, ba = threshold.optimum(r["best"][present], r["absent"][present])
    out["cosine"] = dict(**evaluate.summarise(r, W, Wp, Wp, present), frozen_minus_cosine=evaluate.diffs(frozen, r, W, Wp, Wp, present),
                         at_frozen_threshold=dict(found=f, false_found=ff, balanced_accuracy=(f + 1 - ff) / 2),
                         s05_optimum_threshold=round(t_raw, 2), s05_optimum_balanced_accuracy=ba)
    print("cosine:", {k: v for k, v in out["cosine"].items() if k != "frozen_minus_cosine"}, flush=True)

    # the frozen method with the own camera removed
    jobs = [(c, m, params) for c in np.unique(qcam)]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"), initializer=load, initargs=(args.index,)) as ex:
        res = {}
        for part in ex.map(own_camera_job, jobs):
            res.update(part)
    rr = {k: np.array([res[i][j] for i in range(len(Q))], float) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has", "absent"))}
    p, a = rr["best"][present], rr["absent"][present]
    f, ff = threshold.rates(p, a, t)
    t_raw, _, ba = threshold.optimum(p, a)
    out["own_camera_removed"] = dict(**evaluate.summarise(rr, W, Wp, Wp, present), minus_cosine=evaluate.diffs(rr, r, W, Wp, Wp, present),
                                     at_frozen_threshold=dict(found=f, false_found=ff, balanced_accuracy=(f + 1 - ff) / 2),
                                     optimum_threshold=round(t_raw, 2), optimum_balanced_accuracy=ba,
                                     present_median=float(np.median(p)), absent_median=float(np.median(a)))
    print("own camera removed:", {k: v for k, v in out["own_camera_removed"].items() if k != "minus_cosine"}, flush=True)
    print("saved", common.save_json(out, "s05_diagnostics.json"))


if __name__ == "__main__":
    main()
