"""Supplementary analysis added after the first results (it changes neither rule nor outcome): every method with the
query's own camera removed from the gallery before its offline part. CPU only.

Each query crop is cut from the videos of the index, so the sighting of its own tracklet, a near-duplicate of the query,
is in the gallery. The primary protocol leaves the own camera out only at ranking time. A gallery-side method that mixes
sightings across cameras (DBA, cross-camera DBA) can carry that near-duplicate into the other-camera sightings of the
query's vehicle, and a query-side method can use it as a neighbour; a photo from outside the videos has no near-duplicate.
Here, for a query from camera c, the gallery is the sightings of the other cameras only, and the method's offline part is
computed on it (absent condition: also without the query's vehicle). The ranking, the metrics, the folds, the parameter
selection and the resamples are those of evaluate.py; cosine is unaffected by the removal (its scores of the other
cameras do not depend on the rest of the gallery).

Also: the threshold of the S02 rule (threshold.py) computed in this setting for cosine and for the chosen method, to show
how far the near-duplicate shifts the decision scores.

  uv run python own_camera.py        # -> results/own_camera_removed.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"  # several processes; small matrices

import multiprocessing  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402
import evaluate  # noqa: E402
import matching  # noqa: E402
import threshold  # noqa: E402

D = None


def _init():
    global D
    D = evaluate.load_s02()


def run(job):
    """Per-query values of one method and setting, the own camera removed from the gallery."""
    m, params = job
    G, cam, lab, Q, qcam, qgid = D["G"], D["cam"], D["lab"], D["Q"], D["qcam"], D["qgid"]
    st = {c: matching.prepare(m, G[cam != c], cam[cam != c], params) for c in np.unique(qcam)}
    rows = []
    for i in range(len(Q)):
        k = cam != qcam[i]
        rows.append(evaluate.query_metrics(matching.score(m, Q[i], st[qcam[i]]), qcam[i], qgid[i], D["n_other"][i], cam[k], lab[k]))
    r = {k: np.array([x[j] for x in rows]) for j, k in enumerate(("ap", "A", "r1", "r5", "best", "has"))}
    r["absent"] = np.full(len(Q), np.nan)
    for v in np.unique(qgid):
        qs = [i for i in np.flatnonzero(qgid == v) if r["has"][i]]
        for c in sorted({qcam[i] for i in qs}):
            keep = (lab != v) & (cam != c)
            s = matching.prepare(m, G[keep], cam[keep], params)
            for i in qs:
                if qcam[i] == c:
                    r["absent"][i] = matching.score(m, Q[i], s).max()
    return m, params, r


def main():
    _init()
    t0 = time.time()
    jobs = [(m, p) for m, (_, _, grid, _) in matching.METHODS.items() for p in grid]
    jobs.sort(key=lambda j: j[0] != "k_reciprocal")  # the slowest first
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        done = list(ex.map(run, jobs))
    print(f"{len(jobs)} settings in {time.time() - t0:.1f} s", flush=True)
    raw = {m: [None] * len(g) for m, (_, _, g, _) in matching.METHODS.items()}
    for m, p, r in done:
        raw[m][matching.METHODS[m][2].index(p)] = r

    comp = common.load_json("comparison.json")
    per_q = common.load_json("per_query.json")
    qgid, vehicles = D["qgid"], D["vehicles"]
    counts = evaluate.bootstrap_counts(len(vehicles))
    vpos = {int(v): i for i, v in enumerate(vehicles)}
    W = counts[:, [vpos[int(g)] for g in qgid]]
    fold = evaluate.folds_of(vehicles)
    base = raw["cosine"][0]
    present = base["has"].astype(bool)
    Wp = W[:, present]
    # cosine is unaffected by removing the own camera: same per-query values as in the primary evaluation
    for k in ("ap", "best", "absent"):
        ref = np.array(per_q["methods"]["cosine"]["full"][k], float)
        assert np.allclose(np.nan_to_num(np.round(base[k], 6)), np.nan_to_num(ref), atol=1e-6), k
    out = dict(added_after_first_results=True, note=__doc__.split("\n\n")[1].replace("\n", " "), methods={})
    for m, runs in raw.items():
        grid = matching.METHODS[m][2]
        cv, chosen, full = evaluate.cross_validate(runs, qgid, fold)
        out["methods"][m] = dict(cv=dict(params_per_fold=[grid[j] for j in chosen], **evaluate.summarise(cv, W, Wp, Wp, present),
                                         vs_cosine=evaluate.diffs(cv, base, W, Wp, Wp, present),
                                         vs_primary_protocol=dict(mAP=float(cv["ap"].mean() - comp["methods"][m]["cv"]["mAP"]),
                                                                  auroc=evaluate.auroc(cv["best"][present], cv["absent"][present]) - comp["methods"][m]["cv"]["auroc"])),
                                 full=dict(params=grid[full], **evaluate.summarise(runs[full], W, Wp, Wp, present),
                                           vs_cosine=evaluate.diffs(runs[full], base, W, Wp, Wp, present)))
        print(f"{m}: cv mAP {out['methods'][m]['cv']['mAP']:.4f} ({out['methods'][m]['cv']['vs_cosine']['mAP']['diff']:+.4f}), "
              f"AUROC {out['methods'][m]['cv']['auroc']:.4f} ({out['methods'][m]['cv']['vs_cosine']['auroc']['diff']:+.4f})", flush=True)
    # threshold of the S02 rule in this setting, for cosine and the chosen method with its deployed setting
    out["threshold"] = {}
    for m, p in (("cosine", {}), (comp["outcome"]["chosen"], comp["outcome"]["params"])):
        r = raw[m][matching.METHODS[m][2].index(p)]
        pp, aa = r["best"][present], r["absent"][present]
        t_raw, s_opt, ba = threshold.optimum(pp, aa)
        boot = np.array([threshold.optimum(pp, aa, w, w)[0] for w in Wp])
        f, ff = threshold.rates(pp, aa, round(t_raw, 2))
        t_sel = common.load_json("selection.json")["threshold"]["value"]
        fs, ffs = threshold.rates(pp, aa, t_sel)
        out["threshold"][m] = dict(params=p, threshold=round(t_raw, 2), threshold_unrounded=t_raw, threshold_ci=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                                   balanced_accuracy_max=ba, found=f, false_found=ff, present_median=float(np.median(pp)), absent_median=float(np.median(aa)),
                                   at_selected_threshold=dict(threshold=t_sel, found=fs, false_found=ffs, balanced_accuracy=(fs + 1 - ffs) / 2),
                                   auroc=evaluate.auroc(pp, aa), auroc_ci=[float(x) for x in np.percentile(evaluate.auroc(pp, aa, Wp, Wp), [2.5, 97.5])],
                                   distributions=dict(present=[float(x) for x in pp], absent=[float(x) for x in aa]))
    # cosine with the own camera kept: the threshold rule applied to cosine in the primary setting (reference)
    r = evaluate.evaluate_params("cosine", {}, D)[False]
    pp, aa = r["best"][present], r["absent"][present]
    t_raw, _, ba = threshold.optimum(pp, aa)
    boot = np.array([threshold.optimum(pp, aa, w, w)[0] for w in Wp])
    f, ff = threshold.rates(pp, aa, round(t_raw, 2))
    out["threshold"]["cosine_primary_setting"] = dict(threshold=round(t_raw, 2), threshold_unrounded=t_raw, threshold_ci=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                                                      balanced_accuracy_max=ba, found=f, false_found=ff, present_median=float(np.median(pp)), absent_median=float(np.median(aa)))
    print(out["threshold"])
    print("saved", common.save_json(out, "own_camera_removed.json"))


if __name__ == "__main__":
    main()
