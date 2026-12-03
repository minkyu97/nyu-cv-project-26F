"""The one evaluation of S05 with the frozen selection (results/selection.json). CPU only.

Refuses to run unless results/selection.json, results/comparison.json and results/threshold.json are committed and
unchanged, and unless the index's manifest holds the frozen matching method, parameters and threshold.

Protocol of evaluate.py and threshold.py, unchanged: one query per GT tracklet of S05 (1,779, queries.py), the sightings of
the query's camera left out at ranking time, a query without a correct sighting scores AP = 0; primary mAP, metric A,
Rank-1, Recall@5; the scores come from vehicle_search.search.score() with the matching of the index's manifest (the
scoring of the demo). Present / absent / missing as in evaluate.py (leave-vehicle-out, the method's offline part
recomputed on the reduced gallery); found and false-found rates at the frozen threshold. Intervals: 1,000 bootstrap
resamples of the S05 vehicles (numpy default_rng(0), multinomial counts).

Diagnostic, not used: the threshold that the S02 rule would choose on S05.

  uv run python evaluate_s05.py --index <S05 index built with the selection>     # -> results/s05.json
"""
import argparse
import collections
import json
import os
import subprocess

import numpy as np

import common
import evaluate
import matching
import threshold
from vehicle_search import config, dataset, search
from vehicle_search.index import load_index

FROZEN = ("results/selection.json", "results/comparison.json", "results/threshold.json")


def check_frozen():
    for f in FROZEN:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=common.EXP, capture_output=True).returncode == 0
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=common.EXP).returncode == 0
        if not (tracked and clean):
            raise SystemExit(f"{f} must be committed and unchanged before S05 is evaluated")
    return subprocess.run(["git", "log", "-1", "--format=%H", "--", "results/selection.json"], cwd=common.EXP, capture_output=True,
                          text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="S05 index built with the frozen selection")
    args = ap.parse_args()
    commit = check_frozen()
    sel = common.load_json("selection.json")
    m, params, t = sel["matching"]["method"], sel["matching"]["params"], sel["threshold"]["value"]
    idx = load_index(args.index)
    man = idx.manifest
    if man["matching"] != dict(method=m, params=params) or man["threshold"] != t or man["scenarios"] != ["S05"]:
        raise SystemExit(f"the index does not hold the frozen selection: {man['matching']}, threshold {man['threshold']}, {man['scenarios']}")
    if man["models"]["embedder"].get("checkpoint_sha256") != common.CHECKPOINT_SHA256:
        raise SystemExit("the index was not built with the fine-tuned embedder")
    labels = json.load(open(os.path.join(args.index, "gt_labels.json")))["labels"]
    G, cam = idx.embeddings, np.array([s["camera"] for s in idx.sightings])
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    Z = np.load(os.path.join(common.CACHE, "queries", "S05.npz"))
    Q, qcam, qgid = Z["q_emb"], Z["q_cam"], Z["q_gid"]
    root = config.project_path(config.DEFAULTS["paths"]["dataset"])
    cams = dataset.cameras(root, "S05")
    gt_tracklets = sorted({(cm, int(g)) for cm in cams for g in np.unique(dataset.load_gt(root, "S05", cm)[:, 1])})
    assert sorted(zip(qcam.tolist(), qgid.tolist())) == gt_tracklets and len(Q) == 1779
    cams_of = collections.defaultdict(set)
    for cm, g in gt_tracklets:
        cams_of[g].add(cm)
    n_other = np.array([len(cams_of[int(g)] - {c}) for c, g in zip(qcam, qgid)])
    vehicles = np.array(sorted({g for _, g in gt_tracklets}))

    # scores of the demo (manifest matching) and the experiment's implementation of the same method
    S = search.score(Q, idx).astype(np.float64)
    st = matching.prepare(m, G, cam, params)
    S_exp = np.stack([matching.score(m, Q[i], st) for i in range(len(Q))])
    max_dev = float(np.abs(S - S_exp).max())
    assert max_dev < 1e-6, max_dev
    rows = [evaluate.query_metrics(S[i], qcam[i], qgid[i], n_other[i], cam, lab) for i in range(len(Q))]
    r = {k: np.array([x[j] for x in rows]) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has"))}
    present, missing = r["has"].astype(bool), ~r["has"].astype(bool)
    r["absent"] = np.full(len(Q), np.nan)
    for v in np.unique(qgid):
        qs = [i for i in np.flatnonzero(qgid == v) if present[i]]
        if not qs:
            continue
        keep = lab != v
        st_v = matching.prepare(m, G[keep], cam[keep], params)
        for i in qs:
            s = matching.score(m, Q[i], st_v)
            r["absent"][i] = s[cam[keep] != qcam[i]].max()

    counts = np.random.default_rng(0).multinomial(len(vehicles), np.full(len(vehicles), 1.0 / len(vehicles)), size=evaluate.BOOT).astype(np.float64)
    vpos = {int(v): i for i, v in enumerate(vehicles)}
    W = counts[:, [vpos[int(g)] for g in qgid]]
    Wp = W[:, present]
    out = dict(scenario="S05", index=os.path.basename(os.path.abspath(args.index)), selection=dict(method=m, params=params, threshold=t),
               selection_commit=commit, queries=int(len(Q)), vehicles=int(len(vehicles)), present_queries=int(present.sum()),
               missing_queries=int(missing.sum()), sightings=int(len(G)), score_max_abs_difference_demo_vs_experiment=max_dev,
               photo_search=evaluate.summarise(r, W, Wp, Wp, present))
    p, a = r["best"][present], r["absent"][present]
    f, ff = threshold.rates(p, a, t)
    fb = np.array([threshold.rates(p, a, t, w, w) for w in Wp])

    top, ret, cor, rel = 0, 0, 0, 0
    for i in np.flatnonzero(present):
        v = cam != qcam[i]
        s, pos = S[i][v], lab[v] == qgid[i]
        o = np.argsort(-s, kind="stable")
        top += bool(pos[o[0]] and s[o[0]] >= t)
        keep = s >= t
        ret, cor, rel = ret + int(keep.sum()), cor + int((keep & pos).sum()), rel + int(pos.sum())
    out["at_frozen_threshold"] = dict(threshold=t, found=f, found_ci=[float(x) for x in np.percentile(fb[:, 0], [2.5, 97.5])],
                                      false_found=ff, false_found_ci=[float(x) for x in np.percentile(fb[:, 1], [2.5, 97.5])],
                                      balanced_accuracy=(f + 1 - ff) / 2, top_correct_and_above=top / present.sum(),
                                      precision=cor / ret if ret else None, recall=cor / rel,
                                      returned_per_present_query=ret / present.sum(),
                                      missing_found=float(np.mean(r["best"][missing] >= t)) if missing.any() else None)
    t_raw, s_opt, ba = threshold.optimum(p, a)
    out["diagnostic_s05_optimum_not_used"] = dict(threshold=round(t_raw, 2), threshold_unrounded=t_raw, balanced_accuracy=ba,
                                                  note="the threshold the S02 rule would choose on S05; reported only to show how "
                                                       "the S02 threshold transfers, not used")
    out["distributions"] = dict(present=[float(x) for x in p], absent=[float(x) for x in a], missing=[float(x) for x in r["best"][missing]],
                                present_median=float(np.median(p)), absent_median=float(np.median(a)))
    lo, hi = 0.0, 1.0
    out["curve"] = [dict(threshold=round(x, 2), **dict(zip(("found", "false_found"), threshold.rates(p, a, x))))
                    for x in np.arange(lo, hi + 1e-9, 0.01)]
    print("saved", common.save_json(out, "s05.json"))
    pq = {k: [round(float(x), 6) for x in r[k]] for k in ("ap", "A", "r1", "r5", "best", "absent")}
    pq["queries"] = [dict(camera=str(c), vehicle=int(g)) for c, g in zip(qcam, qgid)]
    print("saved", common.save_json(pq, "per_query_s05.json", indent=None))
    ps = out["photo_search"]
    print(f"S05: mAP {ps['mAP']:.4f} {ps['mAP_ci']}, A {ps['A']:.4f}, R1 {ps['R1']:.4f}, R5 {ps['R5']:.4f}, AUROC {ps['auroc']:.4f}; "
          f"at {t}: found {f:.3f}, false-found {ff:.3f}; S05 optimum (not used) {round(t_raw, 2)}")


if __name__ == "__main__":
    main()
