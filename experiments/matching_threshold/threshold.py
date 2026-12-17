"""The "Not found" threshold of the method chosen by evaluate.py, on S02, and the frozen selection (results/selection.json).
CPU only.

Decision: a query is "found" when its decision score (its best score over the gallery, own camera left out) is at or above
the threshold t. Conditions as in evaluate.py: present (the vehicle has a correct sighting in another camera), absent
(leave-vehicle-out, the method's offline part recomputed on the reduced gallery), missing (no correct sighting in another
camera; reported separately).

Threshold rule: the threshold that maximises the balanced accuracy, BA(t) = (found rate on present queries + 1 - false-found
rate on absent queries) / 2. BA is constant between consecutive distinct decision scores; the candidate thresholds are the
decision scores themselves (t = s gives the interval just below s). The maximising candidate with the lowest score s is
taken and the threshold is the midpoint between s and the next lower distinct decision score, rounded to two decimals.
Its 95 % interval comes from the same 1,000 vehicle resamples as in evaluate.py (the unrounded threshold of each resample).
Operating points: for a false-found rate of at most 5, 10 and 20 %, the lowest decision score s with FF(s) <= that rate.

Per threshold (table): found rate (present), false-found rate (absent), the share of present queries whose top result is
correct and at or above the threshold, and the precision and recall of the result lists of the present queries (sightings
of the other cameras at or above the threshold; micro-averaged over the present queries: correct returned / returned,
correct returned / correct sightings in the gallery).

  uv run python threshold.py          # -> results/threshold.json, results/selection.json
"""
import argparse
import math

import numpy as np

import common
import evaluate
import matching

OPERATING_FF = (0.05, 0.10, 0.20)
RULE = ("the threshold that maximises the balanced accuracy of the found / not-found decision on S02 (present queries "
        "against leave-vehicle-out absent queries), midpoint of the maximising interval of decision scores, rounded to two "
        "decimals")


def rates(p, a, t, wp=None, wa=None):
    wp = np.ones(len(p)) if wp is None else wp
    wa = np.ones(len(a)) if wa is None else wa
    return float(wp @ (p >= t) / wp.sum()), float(wa @ (a >= t) / wa.sum())


def optimum(p, a, wp=None, wa=None):
    """-> (unrounded threshold, its candidate score s, BA). Vectorised over the candidate scores."""
    wp = np.ones(len(p)) if wp is None else wp
    wa = np.ones(len(a)) if wa is None else wa
    cand = np.unique(np.r_[p, a])
    F = (wp[None, :] * (p[None, :] >= cand[:, None])).sum(1) / wp.sum()
    FF = (wa[None, :] * (a[None, :] >= cand[:, None])).sum(1) / wa.sum()
    ba = (F + 1 - FF) / 2
    k = int(np.argmax(ba))  # lowest maximising score
    lo = cand[k - 1] if k > 0 else cand[k] - 0.01
    return float((lo + cand[k]) / 2), float(cand[k]), float(ba[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.parse_args()
    comp = common.load_json("comparison.json")
    m, params = comp["outcome"]["chosen"], comp["outcome"]["params"]
    d = evaluate.load_s02()
    r = evaluate.evaluate_params(m, params, d)[False]
    present, missing = r["has"].astype(bool), ~r["has"].astype(bool)
    p, a = r["best"][present], r["absent"][present]
    G, cam, lab, Q, qcam, qgid = d["G"], d["cam"], d["lab"], d["Q"], d["qcam"], d["qgid"]
    st = matching.prepare(m, G, cam, params)
    S = np.stack([matching.score(m, Q[i], st) for i in range(len(Q))])
    assert np.array_equal(np.array([S[i][cam != qcam[i]].max() for i in range(len(Q))]), r["best"])

    counts = evaluate.bootstrap_counts(len(d["vehicles"]))
    vpos = {int(v): i for i, v in enumerate(d["vehicles"])}
    W = counts[:, [vpos[int(g)] for g in qgid[present]]]
    t_raw, s_opt, ba = optimum(p, a)
    t = round(t_raw, 2)
    boot = np.array([optimum(p, a, w, w)[0] for w in W])
    au = evaluate.auroc(p, a, W, W)

    def at(t):
        f, ff = rates(p, a, t)
        top, ret, cor, rel = 0, 0, 0, 0
        for i in np.flatnonzero(present):
            v = cam != qcam[i]
            s, pos = S[i][v], lab[v] == qgid[i]
            o = np.argsort(-s, kind="stable")
            top += bool(pos[o[0]] and s[o[0]] >= t)
            keep = s >= t
            ret, cor, rel = ret + int(keep.sum()), cor + int((keep & pos).sum()), rel + int(pos.sum())
        return dict(threshold=t, found=f, false_found=ff, balanced_accuracy=(f + 1 - ff) / 2, top_correct_and_above=top / present.sum(),
                    precision=cor / ret if ret else None, recall=cor / rel, returned_per_present_query=ret / present.sum(),
                    missing_found=float(np.mean(r["best"][missing] >= t)) if missing.any() else None)

    lo = math.floor(np.percentile(a, 5) * 20) / 20
    hi = math.ceil(np.percentile(p, 95) * 20) / 20
    grid = [round(x, 2) for x in np.arange(lo, hi + 1e-9, 0.05)]
    cand = np.unique(np.r_[p, a])
    ops = {}
    for x in OPERATING_FF:
        s = float(cand[np.argmax([rates(p, a, c)[1] <= x for c in cand])])
        ops[f"{x:.2f}"] = at(s)
    fpr, tpr = [1.0], [1.0]
    for c in cand:
        f, ff = rates(p, a, c)
        fpr.append(ff)
        tpr.append(f)
    fpr.append(0.0)
    tpr.append(0.0)
    out = dict(method=m, params=params, rule=RULE, present=int(present.sum()), absent=int(present.sum()), missing=int(missing.sum()),
               auroc=evaluate.auroc(p, a), auroc_ci=[float(x) for x in np.percentile(au, [2.5, 97.5])],
               threshold=t, threshold_unrounded=t_raw, threshold_candidate_score=s_opt, balanced_accuracy_max=ba,
               threshold_ci=[float(x) for x in np.percentile(boot, [2.5, 97.5])], at_threshold=at(t), operating_points=ops,
               table=[at(x) for x in grid],
               distributions=dict(present=[float(x) for x in p], absent=[float(x) for x in a], missing=[float(x) for x in r["best"][missing]],
                                  present_median=float(np.median(p)), absent_median=float(np.median(a))),
               roc=dict(fpr=fpr, tpr=tpr))
    print("saved", common.save_json(out, "threshold.json"))
    sel = dict(matching=dict(method=m, params=params), threshold=dict(value=t, rule=RULE, unrounded=t_raw, ci=out["threshold_ci"],
                                                                        balanced_accuracy=out["at_threshold"]["balanced_accuracy"]),
               selected_on="S02", sources=["results/comparison.json", "results/threshold.json"],
               note="frozen and committed with all S02 results before any S05 number is computed")
    print("saved", common.save_json(sel, "selection.json"))
    print(f"{m} {params}: threshold {t} (unrounded {t_raw:.4f}, interval {out['threshold_ci']}), AUROC {out['auroc']:.4f}, "
          f"at threshold {out['at_threshold']}")


if __name__ == "__main__":
    main()
