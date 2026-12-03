"""Part 1 of the failure analysis on S05 (README, Section 2.4): returned sightings, the stage that fails first, the outcome
the user sees, absent and missing queries, and the mAP decomposition (ceiling, ranking, coverage). CPU only.

Two settings of the scores (README, Section 2.3):
  registered   vehicle_search.search.score() on the index: the registered protocol of experiments/matching_threshold
  own camera removed   for a query from camera c, cross-camera DBA computed on the sightings of the other cameras only
Absent queries (leave-vehicle-out): the sightings labelled with the query's vehicle removed and cross-camera DBA recomputed
(own camera removed: also without the sightings of camera c). Scores always come from search.xcam_dba (or search.cosine),
the functions of the demo, applied to the gallery in question.

Reads stages.py's sighting votes (cache/votes.json) and reference.py's reference gallery (cache/reference/S05.npz).

  uv run python decompose.py --index <final S05 index>     # -> results/decomposition.json, results/per_query.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402

THRESHOLDS = (common.T_DEMO, common.T_REG)
STAGE_CLASSES = ("coverage", "rank_2_5", "rank_below_5", "threshold", "correct")
UNLAB = ("unlabelled_query_vehicle", "unlabelled_other_vehicle", "unlabelled_no_gt")
KINDS = ("correct", "wrong") + UNLAB
G = {}  # data shared with the worker processes (fork)


def gallery(E, cams):
    """A minimal index for the matching functions of vehicle_search.search: embeddings and cameras of one scenario."""
    return SimpleNamespace(embeddings=np.asarray(E, np.float32), sightings=[{"scenario": common.SCENARIO, "camera": str(c)} for c in cams],
                           derived={})


def xcam(Q, E, cams):
    from vehicle_search import search

    m = common.MATCHING["params"]
    return search.xcam_dba(Q, gallery(E, cams), m["k"], m["alpha"]).astype(np.float64)


def cosine(Q, E):
    from vehicle_search import search

    return search.cosine(Q, gallery(E, np.zeros(len(E), str))).astype(np.float64)


# ── per-query metrics (experiments/matching_threshold, evaluate.query_metrics) ────────────────────────────────────────
def query_metrics(s, qcam, qgid, n_other, gcam, glab):
    """(AP primary, AP metric A, Rank-1, Recall@5, has a correct sighting in another camera)"""
    v = np.flatnonzero(gcam != qcam)
    o = v[np.argsort(-s[v], kind="stable")]
    pos = glab[o] == qgid
    if not pos.any():
        return 0.0, 0.0, 0.0, 0.0, False
    rk = np.flatnonzero(pos) + 1
    ap = float(np.mean(np.arange(1, len(rk) + 1) / rk))
    pc = gcam[o]
    first = np.zeros(len(o), bool)
    first[np.flatnonzero(pos)[np.unique(pc[pos], return_index=True)[1]]] = True
    hits = first[~pos | first]
    rka = np.flatnonzero(hits) + 1
    a = float(np.sum(np.arange(1, len(rka) + 1) / rka) / n_other)
    return ap, a, float(pos[0]), float(pos[:5].any()), True


def kind_of(row, v):
    """Kind of sighting `row` for a query of vehicle v: correct, wrong, or unlabelled by its most-voted GT id."""
    lab = G["lab"][row]
    if lab == v:
        return "correct"
    if lab >= 0:
        return "wrong"
    mv = G["most_voted"][row]
    return "unlabelled_no_gt" if mv < 0 else "unlabelled_query_vehicle" if mv == v else "unlabelled_other_vehicle"


def record(s, i):
    """Per-query description of scores s [N] (own camera included or not; it is never ranked)."""
    D = G
    v, c = int(D["qgid"][i]), D["qcam"][i]
    o = common.ranking(s, c, D["cam"])
    pos = D["lab"][o] == v
    ap, a, r1, r5, has = query_metrics(s, c, v, D["n_other"][i], D["cam"], D["lab"])
    r = dict(ap=ap, A=a, r1=r1, r5=r5, present=bool(has), top=int(o[0]), top_score=float(s[o[0]]), top_kind=kind_of(o[0], v))
    if has:
        k = int(np.flatnonzero(pos)[0])
        w = int(np.flatnonzero(~pos)[0])
        r.update(rank=k + 1, C=int(o[k]), C_score=float(s[o[k]]), W=int(o[w]), W_score=float(s[o[w]]), W_kind=kind_of(o[w], v),
                 margin=float(s[o[w]] - s[o[k]]), n_correct=int(pos.sum()))
    for t in THRESHOLDS:
        ret = o[s[o] >= t]
        cnt = {k: 0 for k in KINDS}
        for j in ret:
            cnt[kind_of(j, v)] += 1
        r[f"returned_{t}"] = cnt
    return r


def absent_job(args):
    """Leave-vehicle-out best score and first sighting of query i (own camera removed or not)."""
    i, own_removed = args
    D = G
    v, c = int(D["qgid"][i]), D["qcam"][i]
    keep = D["lab"] != v
    if own_removed:
        keep &= D["cam"] != c
    rows = np.flatnonzero(keep)
    s = xcam(D["Q"][i:i + 1], D["E"][rows], D["cam"][rows])[0]
    other = np.flatnonzero(D["cam"][rows] != c)
    j = other[np.argsort(-s[other], kind="stable")[0]]
    return i, float(s[j]), int(rows[j])


def absent_vehicle_job(v):
    """Registered leave-vehicle-out for all present queries of vehicle v (one gallery per vehicle)."""
    D = G
    qs = [i for i in np.flatnonzero(D["qgid"] == v) if D["present"][i]]
    if not qs:
        return []
    rows = np.flatnonzero(D["lab"] != v)
    S = xcam(D["Q"][qs], D["E"][rows], D["cam"][rows])
    out = []
    for s, i in zip(S, qs):
        other = np.flatnonzero(D["cam"][rows] != D["qcam"][i])
        j = other[np.argsort(-s[other], kind="stable")[0]]
        out.append((int(i), float(s[j]), int(rows[j])))
    return out


def own_camera_scores():
    """[queries, sightings] scores with the own camera removed before cross-camera DBA (own camera: -inf, never ranked)."""
    D = G
    S = np.full((len(D["Q"]), len(D["E"])), -np.inf)
    for c in np.unique(D["qcam"]):
        rows = np.flatnonzero(D["cam"] != c)
        qs = np.flatnonzero(D["qcam"] == c)
        S[np.ix_(qs, rows)] = xcam(D["Q"][qs], D["E"][rows], D["cam"][rows])
    return S


# ── summaries ─────────────────────────────────────────────────────────────────────────────────────────────────────
def stage_class(r, t):
    if not r["present"]:
        return "coverage"
    if r["rank"] > 5:
        return "rank_below_5"
    if r["rank"] > 1:
        return "rank_2_5"
    return "threshold" if r["top_score"] < t else "correct"


def summarise_setting(R, W, absent):
    """Returned sightings, stage classes, user outcomes, absent and missing queries for one setting of the scores."""
    present = np.array([r["present"] for r in R])
    out = dict(queries=len(R), present=int(present.sum()), missing=int((~present).sum()))
    for t in THRESHOLDS:
        o = {}
        # returned sightings of present queries
        cnt = np.array([[r[f"returned_{t}"][k] for k in KINDS] for r in R], float)
        P = cnt[present]
        tot = P.sum(0)
        n_ret = P.sum(1)
        o["returned_present"] = dict(totals={k: int(x) for k, x in zip(KINDS, tot)}, returned=int(tot.sum()),
                                     per_query_mean={k: float(x) for k, x in zip(KINDS, P.mean(0))},
                                     per_query_returned_mean=float(n_ret.mean()), per_query_returned_median=float(np.median(n_ret)),
                                     precision=float(tot[0] / tot.sum()) if tot.sum() else None,
                                     precision_labelled=float(tot[0] / (tot[0] + tot[1])) if tot[0] + tot[1] else None,
                                     recall=float(tot[0] / sum(r["n_correct"] for r in R if r["present"])),
                                     queries_with_wrong=common.share_ci(cnt[:, 1] > 0, W, present),
                                     queries_with_unlabelled=common.share_ci(cnt[:, 2:].sum(1) > 0, W, present),
                                     queries_with_wrong_or_unlabelled=common.share_ci(cnt[:, 1:].sum(1) > 0, W, present),
                                     queries_with_nothing=common.share_ci(cnt.sum(1) == 0, W, present))
        miss = ~present
        o["returned_missing"] = dict(queries=int(miss.sum()), returned={k: int(x) for k, x in zip(KINDS, cnt[miss].sum(0))},
                                     found=int(sum(R[i]["top_score"] >= t for i in np.flatnonzero(miss))))
        # stage that fails first
        cls = np.array([stage_class(r, t) for r in R])
        o["stage"] = {k: common.share_ci(cls == k, W) for k in STAGE_CLASSES}
        rk = np.isin(cls, ("rank_2_5", "rank_below_5"))
        top_kind = np.array([r["top_kind"] for r in R])
        above = np.array([r["top_score"] >= t for r in R])
        o["ranking_first_result"] = {k: dict(at_or_above=int((rk & (top_kind == k) & above).sum()), below=int((rk & (top_kind == k) & ~above).sum()))
                                     for k in KINDS[1:]}
        # outcome seen by the user (present queries)
        r1 = np.array([r["present"] and r["rank"] == 1 for r in R])
        o["user_present"] = dict(correct_first=common.share_ci(r1 & above, W, present),
                                 wrong_first=common.share_ci(~r1 & above, W, present),
                                 not_found=common.share_ci(~above, W, present))
        # absent queries (leave-vehicle-out)
        ab_best = np.array([absent[i][0] if present[i] else np.nan for i in range(len(R))])
        ff = present & (ab_best >= t)
        ab_kind = np.array([kind_of(absent[i][1], int(G["qgid"][i])) if present[i] else "" for i in range(len(R))])
        o["absent"] = dict(false_found=common.share_ci(ff, W, present),
                           false_found_first={k: common.share_ci(ff & (ab_kind == k), W, present) for k in KINDS[1:]})
        out[str(t)] = o
    out["ranking"] = dict(rank1=common.mean_ci([r["r1"] for r in R], W), recall5=common.mean_ci([r["r5"] for r in R], W),
                          mAP=common.mean_ci([r["ap"] for r in R], W), A=common.mean_ci([r["A"] for r in R], W),
                          top1_errors=int(sum(r["present"] and r["rank"] > 1 for r in R)),
                          rank_median_of_errors=float(np.median([r["rank"] for r in R if r["present"] and r["rank"] > 1])),
                          top1_error_first_kind={k: int(sum(r["present"] and r["rank"] > 1 and r["top_kind"] == k for r in R)) for k in KINDS[1:]})
    return out


def decomposition(D, W, covered):
    """Metric A of the index, the reference and the restricted reference; ranking and coverage loss (README, Section 2.4)."""
    Z = np.load(os.path.join(common.CACHE, "reference", "S05.npz"))
    R, rcam, rgid = Z["r_emb"], Z["r_cam"], Z["r_gid"]
    assert sorted(zip(rcam.tolist(), rgid.tolist())) == sorted(zip(D["qcam"].tolist(), D["qgid"].tolist()))
    keep = np.array([(c, int(g)) in covered for c, g in zip(rcam, rgid)])
    Q, n = D["Q"], len(D["Q"])

    def scores(E, cams, setting):
        if setting == "cosine":
            return cosine(Q, E)
        if setting == "registered":
            return xcam(Q, E, cams)
        S = np.full((n, len(E)), -np.inf)
        for c in np.unique(D["qcam"]):
            rows, qs = np.flatnonzero(cams != c), np.flatnonzero(D["qcam"] == c)
            S[np.ix_(qs, rows)] = xcam(Q[qs], E[rows], cams[rows])
        return S

    out = {}
    for setting in ("registered", "own_camera_removed", "cosine"):
        res = {}
        for name, E, gc, gl in (("index", D["E"], D["cam"], D["lab"]), ("reference", R, rcam, rgid),
                                ("restricted_reference", R[keep], rcam[keep], rgid[keep])):
            S = scores(E, gc, setting)
            m = np.array([query_metrics(S[i], D["qcam"][i], D["qgid"][i], D["n_other"][i], gc, gl)[:4] for i in range(n)])
            res[name] = m
        A = {k: v[:, 1] for k, v in res.items()}
        out[setting] = dict(
            **{f"{k}_{name}": common.mean_ci(v[:, j], W) for k, v in res.items() for j, name in enumerate(("mAP", "A", "R1", "R5"))},
            total=common.diff_ci(A["index"], A["reference"], W), ranking_loss=common.diff_ci(A["index"], A["restricted_reference"], W),
            coverage_loss=common.diff_ci(A["restricted_reference"], A["reference"], W))
        print(setting, {k: round(out[setting][k]["diff"], 4) for k in ("total", "ranking_loss", "coverage_loss")},
              "A index / ref / restricted", round(A["index"].mean(), 4), round(A["reference"].mean(), 4),
              round(A["restricted_reference"].mean(), 4), flush=True)
    out["reference_gallery"] = dict(entries=int(len(R)), restricted_entries=int(keep.sum()))
    return out


def relaxed_labels(D, W, votes):
    """Diagnostic added after the first results (README, Section 3.4): an unlabelled sighting takes its most-voted GT id
    when that id has at least 3 votes (the label rule without its 50 % condition). Registered scores; coverage, Rank-1,
    the metrics and the decomposition of metric A with these labels."""
    lab_r = D["lab"].copy()
    for j in np.flatnonzero(D["lab"] < 0):
        mv = int(D["most_voted"][j])
        if mv >= 0 and votes[D["sid"][j]][str(mv)] >= 3:
            lab_r[j] = mv
    n = len(D["Q"])
    m = np.array([query_metrics(D["S"][i], D["qcam"][i], D["qgid"][i], D["n_other"][i], D["cam"], lab_r) for i in range(n)])
    m0 = np.array([query_metrics(D["S"][i], D["qcam"][i], D["qgid"][i], D["n_other"][i], D["cam"], D["lab"]) for i in range(n)])
    covered = {(c, int(g)) for c, g in zip(D["cam"], lab_r) if g >= 0}
    Z = np.load(os.path.join(common.CACHE, "reference", "S05.npz"))
    R, rcam, rgid = Z["r_emb"], Z["r_cam"], Z["r_gid"]
    keep = np.array([(c, int(g)) in covered for c, g in zip(rcam, rgid)])
    S_ref, S_res = xcam(D["Q"], R, rcam), xcam(D["Q"], R[keep], rcam[keep])
    A_ref = np.array([query_metrics(S_ref[i], D["qcam"][i], D["qgid"][i], D["n_other"][i], rcam, rgid)[1] for i in range(n)])
    A_res = np.array([query_metrics(S_res[i], D["qcam"][i], D["qgid"][i], D["n_other"][i], rcam[keep], rgid[keep])[1] for i in range(n)])
    r1 = m[:, 2].astype(bool)
    return dict(relabelled_sightings=int((lab_r != D["lab"]).sum()), gt_tracklets_covered=len(covered),
                missing_queries=int((~m[:, 4].astype(bool)).sum()), top1_errors=int((m[:, 4].astype(bool) & ~r1).sum()),
                mAP=common.mean_ci(m[:, 0], W), A=common.mean_ci(m[:, 1], W), R1=common.mean_ci(m[:, 2], W), R5=common.mean_ci(m[:, 3], W),
                R1_minus_gt_labels=common.diff_ci(m[:, 2], m0[:, 2], W), A_minus_gt_labels=common.diff_ci(m[:, 1], m0[:, 1], W),
                restricted_reference_A=common.mean_ci(A_res, W), total=common.diff_ci(m[:, 1], A_ref, W),
                ranking_loss=common.diff_ci(m[:, 1], A_res, W), coverage_loss=common.diff_ci(A_res, A_ref, W))


def compact(x):
    """Floats rounded to 6 decimals (scores are float32), for the per-query file."""
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    D = common.load(args.index)
    votes = json.load(open(os.path.join(common.CACHE, "votes.json")))
    # most-voted GT id with the tie rule of the label rule (Counter.most_common: the first id reaching the count)
    D["most_voted"] = np.array([int(max(votes[s], key=lambda k: votes[s][k])) if votes[s] else -1 for s in D["sid"]])
    lab_check = [(int(D["most_voted"][j]) == D["lab"][j]) for j in range(len(D["sid"])) if D["lab"][j] >= 0]
    assert all(lab_check), "a labelled sighting's most-voted id differs from its label"
    D["E"] = D["G"]
    G.update(D)
    W = common.bootstrap_weights(D)
    # registered protocol: scores of the demo; check against the per-query values of experiments/matching_threshold
    R_reg = [record(D["S"][i], i) for i in range(len(D["Q"]))]
    G["present"] = np.array([r["present"] for r in R_reg])
    mt = json.load(open(os.path.join(common.MT, "results", "per_query_s05.json")))
    best = np.array([r["top_score"] for r in R_reg])
    check = dict(best_score_max_abs_difference=float(np.abs(best - np.array(mt["best"])).max()),
                 ap_identical=bool(np.allclose([r["ap"] for r in R_reg], mt["ap"], atol=1e-6)),
                 A_identical=bool(np.allclose([r["A"] for r in R_reg], mt["A"], atol=1e-6)),
                 r1_identical=bool(np.array_equal([r["r1"] for r in R_reg], mt["r1"])))
    print("registered:", check, flush=True)
    # own camera removed
    S_oc = own_camera_scores()
    R_oc = [record(S_oc[i], i) for i in range(len(D["Q"]))]
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        ab_reg = {i: (s, j) for part in pool.map(absent_vehicle_job, [int(v) for v in D["vehicles"]]) for i, s, j in part}
        ab_oc = {i: (s, j) for i, s, j in pool.map(absent_job, [(int(i), True) for i in np.flatnonzero(G["present"])], chunksize=8)}
    mt_abs = np.array(mt["absent"], float)
    check["absent_max_abs_difference"] = float(max(abs(ab_reg[i][0] - mt_abs[i]) for i in ab_reg))
    print("absent check:", check["absent_max_abs_difference"], f"({time.time() - t0:.0f} s)", flush=True)
    out = dict(index=os.path.basename(D["index_path"]), thresholds=list(THRESHOLDS), check_against_matching_threshold=check,
               registered=summarise_setting(R_reg, W, ab_reg), own_camera_removed=summarise_setting(R_oc, W, ab_oc))
    covered = {(c, int(g)) for c, g in zip(D["cam"], D["lab"]) if g >= 0}
    out["map_decomposition"] = decomposition(D, W, covered)
    out["relaxed_labels_diagnostic"] = relaxed_labels(D, W, votes)
    print("relaxed labels:", {k: v for k, v in out["relaxed_labels_diagnostic"].items() if not isinstance(v, dict)},
          {k: round(out["relaxed_labels_diagnostic"][k]["diff"], 4) for k in ("total", "ranking_loss", "coverage_loss", "R1_minus_gt_labels")})
    out["unlabelled_sightings"] = dict(sightings=int((D["lab"] < 0).sum()),
                                       most_voted_none=int(((D["lab"] < 0) & (D["most_voted"] < 0)).sum()),
                                       most_voted_some=int(((D["lab"] < 0) & (D["most_voted"] >= 0)).sum()))
    print("saved", common.save_json(out, "decomposition.json"))
    n = len(D["Q"])
    pq = dict(note="per-query records in columns (common.to_columns); rows of the sightings refer to sighting_ids",
              queries=dict(camera=[str(c) for c in D["qcam"]], vehicle=[int(g) for g in D["qgid"]]),
              registered=common.to_columns(R_reg), own_camera_removed=common.to_columns(R_oc),
              absent_registered=dict(best=[ab_reg[i][0] if i in ab_reg else None for i in range(n)],
                                     first=[ab_reg[i][1] if i in ab_reg else None for i in range(n)]),
              absent_own_camera_removed=dict(best=[ab_oc[i][0] if i in ab_oc else None for i in range(n)],
                                             first=[ab_oc[i][1] if i in ab_oc else None for i in range(n)]),
              sighting_ids=D["sid"].tolist())
    print("saved", common.save_json(compact(pq), "per_query.json", indent=None))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
