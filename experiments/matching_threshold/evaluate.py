"""Matching methods compared on S02 (photo search), with their effect on the separation of present and absent vehicles, and
the selection rule. CPU only: reads the S02 index and query embeddings of experiments/detector_tracker_search and
results/latency.json (latency.py); imports neither torch nor ultralytics.

Photo search: the protocol of experiments/detector_tracker_search. Queries: its 450 GT query crops (one per GT tracklet,
the crop of its largest GT box). Gallery: every sighting of the index S02_yolo26x_nms040_botsort; at ranking time the
sightings of the query's camera are left out. A sighting is correct if its GT label is the query's vehicle; a query whose
vehicle has no correct sighting in the gallery scores AP = 0, Rank-1 = 0 and Recall@5 = 0.
  primary   the pre-registered photo-search mAP of that experiment (AP normalised by the correct sightings present)
  A         its metric A (GT-tracklet-normalised; missed GT tracklets count)
  Rank-1, Recall@5
Every method scores one query at a time against the gallery (matching.py); its offline part sees the whole gallery and
nothing else, its query part one query; the camera of the query is not given to it.

"Not found" separation. Decision score of a query: its best score over the gallery, own camera left out.
  present   queries whose vehicle has at least one correct sighting in another camera of the index
  absent    leave-vehicle-out: for each present query of vehicle v, every sighting labelled v is removed from the gallery,
            the offline part of the method is recomputed on the reduced gallery, and the query is scored again.
            Unlabelled sightings stay in both conditions.
  missing   queries whose vehicle has no correct sighting in another camera (reported separately, not in the curve)
  AUROC = P(present score > absent score) over all pairs of a present and an absent score (ties count 1/2).

Parameters. Each tuned method has a small grid (matching.METHODS). Its score is estimated by 5-fold cross-validation over
vehicles: the 145 vehicles are permuted with numpy default_rng(2026) and dealt to folds 0-4 in turn; for each fold the
parameters with the highest primary mAP over the queries of the other four folds are chosen (ties: the first in grid
order) and the queries of the fold are scored with them. The cross-validated per-query values (AP, metric A, Rank-1,
Recall@5, present and absent decision scores) are pooled over the folds. The parameters with the highest primary mAP over
all 450 queries (the full-S02 optimum) are reported beside and are the ones a chosen method is deployed with.

Uncertainty: 1,000 bootstrap resamples of the 145 vehicles (numpy default_rng(0), multinomial counts, the resamples of
experiments/detector_tracker_search); every query weighted by the number of draws of its vehicle; the same resamples for
every method, so differences to cosine are paired. 95 % percentile intervals.

Supplementary (reported beside, not used by the rule):
  own-camera variant  the query-side methods (alpha QE, diffusion, k-reciprocal) with their neighbour search restricted to
                      the other cameras. The query crops are cut from the videos of the index, so the sighting of the
                      query's own tracklet is a near-duplicate that a photo from outside would not have; with the camera
                      unknown, the query-side neighbour search of the primary evaluation can use it.
  k_reciprocal_exact  the batch k-reciprocal algorithm for one query (the query also enters the sightings' neighbour lists),
                      with the full-S02 optimum of k_reciprocal, to show what the single-query form gives up.

  uv run python evaluate.py --check-cosine   # only the reproduction of experiments/detector_tracker_search with cosine
  uv run python evaluate.py                  # -> results/comparison.json, results/per_query.json
"""
import argparse
import collections
import json
import os
import time

import numpy as np

import common
import matching
from vehicle_search import config, dataset
from vehicle_search.index import load_index

SEED_BOOT, SEED_FOLDS, FOLDS, BOOT = 0, 2026, 5, 1000
MIN_GAIN, MAX_ADDED_MS = 0.010, 50.0
RULE = ("Keep cosine unless a method (a) raises the cross-validated primary photo-search mAP by at least 0.010 with a 95 % "
        "paired-bootstrap interval above zero, (b) does not lower Rank-1 significantly (cross-validated; the upper end of the "
        "95 % interval of the paired difference is not below zero), (c) does not lower the present/absent AUROC "
        "significantly (cross-validated, same criterion), and (d) adds at most 50 ms per query on the CPU (median CPU time "
        "per query on a gallery of the S05 size with the full-S02-optimum parameters, minus that of cosine). Among the "
        "methods that pass, take the one with the highest cross-validated mAP; the methods whose paired mAP difference to it "
        "has a 95 % interval containing zero count as tied with it, and among the tied methods the rule prefers one without "
        "query-time cost (a dot product with a precomputed gallery), then the simplest (order of matching.SIMPLICITY). The "
        "chosen method is deployed with its full-S02-optimum parameters.")


# ── data ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_s02():
    idx = load_index(common.S02_GALLERY)
    labels = json.load(open(os.path.join(common.S02_GALLERY, "gt_labels.json")))["labels"]
    Z = np.load(common.S02_QUERIES)
    root = config.project_path(config.DEFAULTS["paths"]["dataset"])
    cams = dataset.cameras(root, "S02")
    gts = {cm: dataset.load_gt(root, "S02", cm) for cm in cams}
    gt_tracklets = sorted({(cm, int(g)) for cm in cams for g in np.unique(gts[cm][:, 1])})
    d = dict(idx=idx, G=idx.embeddings, cam=np.array([s["camera"] for s in idx.sightings]),
             lab=np.array([labels[s["sighting_id"]] for s in idx.sightings]), Q=Z["q_emb"], qcam=Z["q_cam"], qgid=Z["q_gid"],
             vehicles=np.array(sorted({g for _, g in gt_tracklets})), gt_tracklets=gt_tracklets)
    assert len(d["Q"]) == len(gt_tracklets) == 450 and len(d["vehicles"]) == 145
    assert sorted(zip(d["qcam"].tolist(), d["qgid"].tolist())) == gt_tracklets
    cams_of = collections.defaultdict(set)
    for cm, g in gt_tracklets:
        cams_of[g].add(cm)
    d["n_other"] = np.array([len(cams_of[int(g)] - {c}) for c, g in zip(d["qcam"], d["qgid"])])
    return d


def bootstrap_counts(n_vehicles):
    rng = np.random.default_rng(SEED_BOOT)  # the resamples of experiments/detector_tracker_search
    return rng.multinomial(n_vehicles, np.full(n_vehicles, 1.0 / n_vehicles), size=BOOT).astype(np.float64)


def folds_of(vehicles):
    perm = np.random.default_rng(SEED_FOLDS).permutation(vehicles)
    return {int(v): i % FOLDS for i, v in enumerate(perm)}


# ── per-query metrics ─────────────────────────────────────────────────────────────────────────────────────────────
def query_metrics(s, qcam, qgid, n_other, gcam, glab):
    """One query's scores s [N] -> (AP primary, AP metric A, Rank-1, Recall@5, best score of the other cameras, has a
    correct sighting). The rankings and metrics of experiments/detector_tracker_search (rank_metrics, supplementary_ap)."""
    v = np.flatnonzero(gcam != qcam)
    o = v[np.argsort(-s[v], kind="stable")]
    pos = glab[o] == qgid
    best = float(s[v].max())
    if not pos.any():
        return 0.0, 0.0, 0.0, 0.0, best, False
    rk = np.flatnonzero(pos) + 1
    ap = float(np.mean(np.arange(1, len(rk) + 1) / rk))
    pc = gcam[o]
    first = np.zeros(len(o), bool)
    first[np.flatnonzero(pos)[np.unique(pc[pos], return_index=True)[1]]] = True
    hits = first[~pos | first]
    rka = np.flatnonzero(hits) + 1
    a = float(np.sum(np.arange(1, len(rka) + 1) / rka) / n_other)
    return ap, a, float(pos[0]), float(pos[:5].any()), best, True


def wmean(x, W):
    return (W @ x) / W.sum(1)


def ci(x, W):
    m = wmean(x, W)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def diff(a, b, W):
    d = wmean(a - b, W)
    out = dict(diff=float(a.mean() - b.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    out["significant"] = bool(out["ci"][0] > 0 or out["ci"][1] < 0)
    return out


def auroc_matrix(p, a):
    """H [n_p, n_a]: 1 if present > absent, 1/2 if equal."""
    return (p[:, None] > a[None, :]) + 0.5 * (p[:, None] == a[None, :])


def auroc(p, a, Wp=None, Wa=None):
    """AUROC of present scores p against absent scores a; with weights [B, n] per resample -> [B] values."""
    H = auroc_matrix(p, a)
    if Wp is None:
        return float(H.mean())
    return np.einsum("bi,ij,bj->b", Wp, H, Wa) / (Wp.sum(1) * Wa.sum(1))


# ── evaluation of one method ──────────────────────────────────────────────────────────────────────────────────────
def evaluate_params(method, params, d, variants=(False,)):
    """Per-query values of one parameter setting: full gallery and leave-vehicle-out absent condition.
    variants: False = primary (no camera information), True = query-side neighbour search restricted to other cameras."""
    G, cam, lab, Q, qcam, qgid = d["G"], d["cam"], d["lab"], d["Q"], d["qcam"], d["qgid"]
    st = matching.prepare(method, G, cam, params)
    out = {}
    for var in variants:
        rows = [query_metrics(matching.score(method, Q[i], st, (cam != qcam[i]) if var else None), qcam[i], qgid[i], d["n_other"][i], cam, lab)
                for i in range(len(Q))]
        r = {k: np.array([x[j] for x in rows]) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has"))}
        r["absent"] = np.full(len(Q), np.nan)
        out[var] = r
    for v in np.unique(qgid):
        qs = [i for i in np.flatnonzero(qgid == v) if out[variants[0]]["has"][i]]
        if not qs:
            continue
        keep = lab != v
        st_v = matching.prepare(method, G[keep], cam[keep], params)
        for var in variants:
            for i in qs:
                s = matching.score(method, Q[i], st_v, (cam[keep] != qcam[i]) if var else None)
                out[var]["absent"][i] = s[cam[keep] != qcam[i]].max()
    return out


def cross_validate(per_param, qgid, fold):
    """per_param: [values of each grid setting]; -> per-query values with the parameters chosen on the other folds, the
    chosen grid index per fold, and the full-S02 optimum."""
    qf = np.array([fold[int(g)] for g in qgid])
    cv = {k: np.zeros_like(per_param[0][k], dtype=float) for k in per_param[0]}
    chosen = []
    for f in range(FOLDS):
        tr, te = qf != f, qf == f
        j = int(np.argmax([p["ap"][tr].mean() for p in per_param]))  # first maximum = first in grid order
        chosen.append(j)
        for k in cv:
            cv[k][te] = per_param[j][k][te]
    full = int(np.argmax([p["ap"].mean() for p in per_param]))
    return cv, chosen, full


def summarise(r, W, Wp, Wa, present):
    s = {}
    for k, name in (("ap", "mAP"), ("A", "A"), ("r1", "R1"), ("r5", "R5")):
        s[name], s[f"{name}_ci"] = float(r[k].mean()), ci(r[k], W)
    p, a = r["best"][present], r["absent"][present]
    s["auroc"], s["auroc_ci"] = auroc(p, a), [float(x) for x in np.percentile(auroc(p, a, Wp, Wa), [2.5, 97.5])]
    return s


def diffs(r, base, W, Wp, Wa, present):
    out = {name: diff(r[k], base[k], W) for k, name in (("ap", "mAP"), ("A", "A"), ("r1", "R1"), ("r5", "R5"))}
    m = auroc(r["best"][present], r["absent"][present], Wp, Wa) - auroc(base["best"][present], base["absent"][present], Wp, Wa)
    out["auroc"] = dict(diff=auroc(r["best"][present], r["absent"][present]) - auroc(base["best"][present], base["absent"][present]),
                        ci=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])
    out["auroc"]["significant"] = bool(out["auroc"]["ci"][0] > 0 or out["auroc"]["ci"][1] < 0)
    return out


def check_cosine(d, r):
    """Reproduction of experiments/detector_tracker_search for this index: mAP (primary and A) and per-query AP."""
    dts = json.load(open(os.path.join(common.DTS, "results", "eval.json")))
    pq = json.load(open(os.path.join(common.DTS, "results", "per_query_ap.json")))
    n = "yolo26x_nms040_botsort"
    assert [(q["camera"], q["vehicle"]) for q in pq["queries"]] == list(zip(d["qcam"].tolist(), d["qgid"].tolist()))
    ref_ap, ref_a = np.array(pq["photo_search"][n]), np.array(pq["supplementary"][f"A/{n}"])
    out = dict(mAP=float(r["ap"].mean()), mAP_reference=dts["photo_search"][n]["mAP"], A=float(r["A"].mean()),
               A_reference=dts["supplementary"]["A"]["results"][n]["mAP"], R1=float(r["r1"].mean()), R1_reference=dts["photo_search"][n]["R1"],
               R5=float(r["r5"].mean()), R5_reference=dts["photo_search"][n]["R5"],
               per_query_ap_max_abs_difference=float(np.abs(np.array([round(float(x), 6) for x in r["ap"]]) - ref_ap).max()),
               per_query_A_max_abs_difference=float(np.abs(np.array([round(float(x), 6) for x in r["A"]]) - ref_a).max()),
               queries_without_correct=int((~r["has"].astype(bool)).sum()),
               queries_without_correct_reference=dts["photo_search"][n]["queries_without_correct"])
    out["identical"] = bool(out["mAP"] == out["mAP_reference"] and out["A"] == out["A_reference"] and out["R1"] == out["R1_reference"]
                            and out["R5"] == out["R5_reference"] and out["per_query_ap_max_abs_difference"] == 0
                            and out["per_query_A_max_abs_difference"] == 0)
    return out


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--check-cosine", action="store_true", help="only reproduce experiments/detector_tracker_search with cosine")
    args = ap.parse_args()
    d = load_s02()
    if args.check_cosine:
        r = evaluate_params("cosine", {}, d)[False]
        c = check_cosine(d, r)
        print(json.dumps(c, indent=1))
        raise SystemExit(0 if c["identical"] else 1)

    lat = common.load_json("latency.json")
    if lat is None:
        raise SystemExit("results/latency.json is missing; run latency.py first")
    qgid, vehicles = d["qgid"], d["vehicles"]
    counts = bootstrap_counts(len(vehicles))
    vpos = {int(v): i for i, v in enumerate(vehicles)}
    W = counts[:, [vpos[int(g)] for g in qgid]]
    fold = folds_of(vehicles)
    res = dict(scenario="S02", gallery=os.path.basename(common.S02_GALLERY), queries=int(len(qgid)), vehicles=int(len(vehicles)),
               boot=BOOT, seed_boot=SEED_BOOT, seed_folds=SEED_FOLDS, folds=FOLDS, fold_of_vehicle={str(k): v for k, v in sorted(fold.items())},
               rule=RULE, methods={}, supplementary={})
    per_q = dict(queries=[dict(camera=str(c), vehicle=int(g)) for c, g in zip(d["qcam"], qgid)], methods={}, supplementary={})
    t_all = time.time()
    raw = {}
    for m, (_, _, grid, _) in matching.METHODS.items():
        t = time.time()
        variants = (False, True) if m in matching.QUERY_SIDE else (False,)
        runs = [evaluate_params(m, p, d, variants) for p in grid]
        raw[m] = {var: [r[var] for r in runs] for var in variants}
        print(f"{m}: {len(grid)} settings, {time.time() - t:.1f} s", flush=True)

    base_runs = raw["cosine"][False]
    present = base_runs[0]["has"].astype(bool)
    assert all((r["has"].astype(bool) == present).all() for m in raw for var in raw[m] for r in raw[m][var])
    Wp = Wa = W[:, present]
    res["present_queries"], res["missing_queries"] = int(present.sum()), int((~present).sum())
    base = base_runs[0]
    res["cosine_check"] = check_cosine(d, base)
    assert res["cosine_check"]["identical"], res["cosine_check"]

    def block(runs, grid):
        cv, chosen, full = cross_validate(runs, qgid, fold)
        o = dict(grid=[dict(params=p, mAP=float(r["ap"].mean()), A=float(r["A"].mean()), R1=float(r["r1"].mean()), R5=float(r["r5"].mean()),
                            auroc=auroc(r["best"][present], r["absent"][present])) for p, r in zip(grid, runs)],
                 cv=dict(params_per_fold=[grid[j] for j in chosen], **summarise(cv, W, Wp, Wa, present), vs_cosine=diffs(cv, base, W, Wp, Wa, present)),
                 full=dict(params=grid[full], **summarise(runs[full], W, Wp, Wa, present), vs_cosine=diffs(runs[full], base, W, Wp, Wa, present)))
        o["missing_best_scores"] = [float(x) for x in runs[full]["best"][~present]]
        pq = dict(cv={k: [round(float(x), 6) for x in v] for k, v in cv.items() if k != "has"},
                  full={k: [round(float(x), 6) for x in runs[full][k]] for k in ("ap", "A", "r1", "r5", "best", "absent")})
        return o, pq, full

    full_idx = {}
    for m, (_, _, grid, qcost) in matching.METHODS.items():
        o, pq, full = block(raw[m][False], grid)
        full_idx[m] = full
        o.update(label=matching.LABEL[m], query_time_cost=qcost, tuned=len(grid) > 1)
        res["methods"][m], per_q["methods"][m] = o, pq
        if True in raw[m]:
            o2, pq2, _ = block(raw[m][True], grid)
            res["supplementary"][f"{m}/own_camera_excluded_from_query_neighbours"], per_q["supplementary"][f"{m}/own_camera_excluded"] = o2, pq2

    # k-reciprocal, batch form for one query, with the full-S02 optimum of the single-query form (reference)
    p = matching.METHODS["k_reciprocal"][2][full_idx["k_reciprocal"]]
    t = time.time()
    for var in (False, True):
        G, cam, lab, Q, qcam = d["G"], d["cam"], d["lab"], d["Q"], d["qcam"]
        rows = [query_metrics(matching.k_reciprocal_exact(Q[i], G, allowed=(cam != qcam[i]) if var else None, **p), qcam[i], qgid[i], d["n_other"][i], cam, lab)
                for i in range(len(Q))]
        r = {k: np.array([x[j] for x in rows]) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has"))}
        r["absent"] = np.full(len(Q), np.nan)
        for i in np.flatnonzero(present):
            keep = lab != qgid[i]
            s = matching.k_reciprocal_exact(Q[i], G[keep], allowed=(cam[keep] != qcam[i]) if var else None, **p)
            r["absent"][i] = s[cam[keep] != qcam[i]].max()
        key = "k_reciprocal_exact" + ("/own_camera_excluded_from_query_neighbours" if var else "")
        res["supplementary"][key] = dict(params=p, **summarise(r, W, Wp, Wa, present), vs_cosine=diffs(r, base, W, Wp, Wa, present))
    print(f"k_reciprocal_exact: {time.time() - t:.1f} s", flush=True)

    # the rule
    cos_ms = lat["methods"]["cosine"]["settings"][0]["cpu_ms_median"]
    passing = []
    for m, o in res["methods"].items():
        if m == "cosine":
            continue
        v = o["cv"]["vs_cosine"]
        setting = next(s for s in lat["methods"][m]["settings"] if s["params"] == o["full"]["params"])
        added = setting["cpu_ms_median"] - cos_ms
        crit = dict(a=bool(v["mAP"]["diff"] >= MIN_GAIN and v["mAP"]["ci"][0] > 0), b=bool(v["R1"]["ci"][1] >= 0),
                    c=bool(v["auroc"]["ci"][1] >= 0), d=bool(added <= MAX_ADDED_MS), added_cpu_ms=added)
        crit["passes"] = all(crit[k] for k in "abcd")
        o["rule"] = crit
        if crit["passes"]:
            passing.append(m)
    outcome = dict(passing=passing)
    if not passing:
        outcome.update(chosen="cosine", reason="no method passes all four criteria")
    else:
        top = max(passing, key=lambda m: res["methods"][m]["cv"]["mAP"])
        cv_ap = {m: np.array(per_q["methods"][m]["cv"]["ap"]) for m in passing}
        tied = [m for m in passing if m == top or diff(cv_ap[m], cv_ap[top], W)["ci"][1] >= 0]
        pool = [m for m in tied if not res["methods"][m]["query_time_cost"]] or tied
        chosen = min(pool, key=matching.SIMPLICITY.index)
        outcome.update(highest_cv_mAP=top, tied_with_highest=tied, chosen=chosen, reason="rule")
    outcome["params"] = res["methods"][outcome["chosen"]]["full"]["params"]
    res["outcome"] = outcome
    res["seconds"] = round(time.time() - t_all, 1)
    print("outcome:", outcome)
    print("saved", common.save_json(res, "comparison.json"))
    print("saved", common.save_json(per_q, "per_query.json", indent=None))


if __name__ == "__main__":
    main()
