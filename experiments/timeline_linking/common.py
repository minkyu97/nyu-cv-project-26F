"""Shared definitions: the pre-registered grid of linking settings, the group scores, the selection rule, paths and JSON
output.

Settings (README, Section 2.3): every combination of
  linking      components, average (average linkage), mutual_knn with k in KS
  threshold    THRESHOLDS (similarity between sightings)
  time gate    none, or max_gap with GAPS seconds
  group score  GROUP_SCORES (ranking of the suggestions)
The same-camera overlap constraint of vehicle_search.link always applies.
"""
import json
import os

import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(EXP, "cache")  # the S02 index with the selected linking, S05 queries (git-ignored)
OUT = os.path.join(EXP, "results")
FIGURES = os.path.join(OUT, "figures")
DTS = os.path.join(EXP, "..", "detector_tracker_search")
SOURCE_INDEX = os.path.join(DTS, "cache", "indexes", "S02_yolo26x_nms040_botsort")  # YOLO26x + BoT-SORT, NMS 0.40, fine-tuned SigLIP2-B 384
QUERIES = os.path.join(DTS, "cache", "queries", "S02.npz")  # the 450 fixed photo-search queries of detector_tracker_search
LINKED_INDEX = os.path.join(CACHE, "indexes", "S02_yolo26x_nms040_botsort")  # copy of SOURCE_INDEX with the selected linking
SCENARIO = "S02"
# Re-run with the final scoring (README, Section 2.8): the S02 index of experiments/matching_threshold rebuilt with its frozen
# selection (cross-camera DBA, k = 3, alpha = 3, threshold 0.78); sightings and embeddings identical to SOURCE_INDEX
FINAL_INDEX = os.path.join(EXP, "..", "matching_threshold", "cache", "indexes", "S02_yolo26x_nms040_botsort_xcam_dba")
RERUNS = (("xcam_dba", "manifest"), ("xcam_dba_nocut", "none"), ("xcam_dba_t074", "0.74"))  # results/<name>: (A) decides, (B), (C)
SELECTION = os.path.join(OUT, RERUNS[0][0], "eval.json")  # the S02 result whose rule choice the demo and the S05 application use

METHODS = ("components", "average", "mutual_knn")
KS = (2, 3, 5)
THRESHOLDS = tuple(round(0.20 + 0.05 * i, 2) for i in range(15))  # 0.20, 0.25, ..., 0.90
GAPS = (None, 10.0, 30.0, 60.0, 120.0)  # None: no time gate
GROUP_SCORES = ("max", "top3_mean", "mean")  # in the order of preference of the rule
TOP_K = 3  # suggestions offered
BASELINE_TAUS = tuple(round(0.01 * i, 2) for i in range(101))  # threshold grid of baseline (i)
BOOT, SEED = 1000, 0

RULE = ("1. For every setting, compute the primary metric: the mean F1 of the first suggestion over the queries that have a "
        "correct sighting in another camera. The best setting has the highest value. "
        "2. Candidates: the settings whose 95 % interval of the paired bootstrap difference to the best includes zero "
        "(lower bound <= 0 <= upper bound); the best is one of them. "
        "3. Among the candidates, prefer (a) no time gate, and if every candidate is gated, the largest maximum gap; "
        "(b) components, then average linkage, then mutual kNN; (c) the higher threshold; (d) for mutual kNN, the smaller k; "
        "(e) the group score max, then top3_mean, then mean; (f) the higher primary metric.")


def linkings():
    """The 375 linking settings: dicts with method, k (mutual_knn only), threshold and gap (None: no gate)."""
    out = []
    for m in METHODS:
        for k in (KS if m == "mutual_knn" else (None,)):
            for gap in GAPS:
                for t in THRESHOLDS:
                    out.append(dict(method=m, k=k, threshold=t, gap=gap))
    return out


def settings():
    """The 1,125 settings: every linking with every group score."""
    return [dict(lk, group_score=g) for lk in linkings() for g in GROUP_SCORES]


def linking_name(s):
    m = s["method"] + (str(s["k"]) if s["k"] is not None else "")
    return f"{m}_t{s['threshold']:.2f}_{'nogate' if s['gap'] is None else 'gap%d' % s['gap']}"


def name(s):
    return f"{linking_name(s)}_{s['group_score']}"


def gate(s):
    """The vehicle_search.link gate specification of a setting (None: no gate)."""
    return None if s["gap"] is None else dict(name="max_gap", params=dict(seconds=float(s["gap"])))


def label(s, group_score=True):
    m = {"components": "Connected components", "average": "Average linkage", "mutual_knn": f"Mutual {s['k']}-NN"}[s["method"]]
    g = "no time gate" if s["gap"] is None else f"gap ≤ {s['gap']:g} s"
    out = f"{m}, threshold {s['threshold']:.2f}, {g}"
    return out + (f", group score {s['group_score']}" if group_score else "")


def preference(s, metric):
    """Sort key of step 3 of the rule (smaller is preferred)."""
    return (s["gap"] is not None, -(s["gap"] or 0.0), METHODS.index(s["method"]), -s["threshold"], s["k"] or 0,
            GROUP_SCORES.index(s["group_score"]), -metric)


def paired_ci(x, y, W):
    """95 % percentile interval of the paired difference mean(x) - mean(y) over the bootstrap weights W [boot, n]."""
    d = (W @ (x - y)) / W.sum(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def select(sets, F, W):
    """The selection rule (RULE). sets: the settings; F: per-query F1 of the first suggestion [n_queries, n_settings] over
    the queries with a correct sighting in another camera; W: bootstrap weights [boot, n_queries].
    -> dict(best, chosen, candidates, metric, ci_vs_best) with indexes into `sets`."""
    metric = F.mean(0)
    top = metric.max()
    best = min((i for i in range(len(sets)) if metric[i] == top), key=lambda i: preference(sets[i], metric[i]))
    D = (W @ (F - F[:, [best]])) / W.sum(1)[:, None]
    lo, hi = np.percentile(D, 2.5, axis=0), np.percentile(D, 97.5, axis=0)
    cand = [i for i in range(len(sets)) if lo[i] <= 0 <= hi[i]]
    chosen = min(cand, key=lambda i: preference(sets[i], metric[i]))
    return dict(best=best, chosen=chosen, candidates=cand, metric=metric, ci_vs_best=np.c_[lo, hi])


def bootstrap_weights(vehicles, query_vehicles, boot=BOOT, seed=SEED):
    """Bootstrap over vehicles (as in experiments/detector_tracker_search): each resample draws len(vehicles) vehicles
    with replacement; a query is weighted by the number of draws of its vehicle. -> [boot, n_queries]."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(vehicles), np.full(len(vehicles), 1.0 / len(vehicles)), size=boot).astype(np.float64)
    pos = {int(v): i for i, v in enumerate(vehicles)}
    return counts[:, [pos[int(g)] for g in query_vehicles]]


def save_json(obj, fname, indent=1, out=None):
    """Write results/<fname>, or <out>/<fname> for a re-run (atomic)."""
    out = out or OUT
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, fname)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)
    return path


def load_json(fname, out=None):
    path = os.path.join(out or OUT, fname)
    return json.load(open(path)) if os.path.exists(path) else None
