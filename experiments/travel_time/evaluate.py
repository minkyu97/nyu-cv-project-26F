"""Section 9.3.6: compare travel-time priors for cross-camera vehicle retrieval.

Conditions (same embeddings, same queries and gallery; only the score changes):
  none   cosine similarity of tracklet embeddings
  range  camera-pair travel-time range learned from S04 GT; candidates outside the range get -10
         (pushed down, not removed, so every condition ranks the same gallery)
  kde    cosine + lambda * log KDE density of the camera-pair travel time; the KDE is fitted on S04 GT
         and lambda is tuned on S04 only (KDE from half of the vehicles, mAP on the other half)

Protocol: track -> track retrieval. Every labelled tracklet
with a correct match in another camera is a query; the gallery is every tracklet of the other cameras.
A tracklet is the box-area-weighted mean of its crop embeddings. Metrics: Rank-1, Recall@5, mAP.
The prior is learned only from S04 (training split, same cameras as S05, different time and vehicles)
and evaluated on S05.

Evaluation sets (built by tracklets.py):
  S05_gt             GT-based, all 19 cameras and all frames
  S05_gt_f1000       GT-based, 6 cameras x frames 1-1000 (Section 9.3.2 subset)
  S05_botsort_f1000  predicted-track-based, BoT-SORT tracklets on the same subset, GT-labelled

Writes results/S05_results.json (all settings, checks and results) and
results/time_prior_comparison.csv (one row per model x set x condition).

Usage:
  uv run python evaluate.py --self-test
  uv run python evaluate.py                      # small run: siglip2_b on S05_gt_f1000
  uv run python evaluate.py --sets S05_gt        # full run, merged into the same results file
  uv run python evaluate.py --sets S05_gt_f1000 --out cache/debug_results.json
"""

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

from tracklets import (CACHE, HERE, MODELS, SETS, centre_diff, check_time, gap, git_state, gt_tracklet_times,
                       order_hash, row_keys)

TRAIN_SCEN = "S04"
EVAL_SETS = ["S05_gt", "S05_gt_f1000", "S05_botsort_f1000"]
CONDITIONS = ["none", "range", "kde"]
RANGE_PENALTY = -10.0
LAMBDA_GRID = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
BOOTSTRAP = 2000
CI_UNIT = "query"  # resampling unit of the paired bootstrap (one query = one labelled tracklet)
# Tracklet, crop and labelling settings (written to config.source of the results JSON).
SOURCE_SETTINGS = ("crops: up to 10 per tracklet, sampled uniformly, 5% padding, max side 320 px; "
                   "BoT-SORT filter: >= 10 frames, inside ROI, not static; "
                   "labels by per-frame Hungarian matching at IoU >= 0.3 and majority vote")
SCOPE = {"S05_gt_f1000": "small", "S05_gt": "full", "S05_botsort_f1000": "small"}


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ── tracklets with embeddings ───────────────────────────────────────────────
def load_set(name, model):
    index = json.load(open(os.path.join(CACHE, name, "index.json")))
    E = np.load(os.path.join(CACHE, name, f"{model}.npy"))
    meta_path = os.path.join(CACHE, name, f"{model}.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if "row_order_sha256" in meta and meta["row_order_sha256"] != order_hash(row_keys(index)):
        sys.exit(f"ERROR: {name}/{model}: embedding row order does not match index.json")
    T, i = [], 0
    for t in index["tracklets"]:
        n = len(t["crops"])
        e = E[i:i + n]
        area = np.array([c["box"][2] * c["box"][3] for c in t["crops"]])
        T.append(dict(cam=t["cam"], tid=t["tid"], gid=t["gid"], t0=t["t0"], t1=t["t1"],
                      wmean=l2n((e * (area / area.sum())[:, None]).sum(0))))
        i += n
    assert i == len(E), f"{name}/{model}: {len(E)} embeddings for {i} crops"
    return T, index


# ── time priors ─────────────────────────────────────────────────────────────
def learn_range_prior(trk):
    """Global window (99th pct gap) and per ordered camera pair (min, max) of centre-time differences."""
    gaps, pair = [], collections.defaultdict(list)
    for a in trk:
        for b in trk:
            if a["gid"] == b["gid"] and a["cam"] != b["cam"]:
                gaps.append(gap(a, b))
                pair[(a["cam"], b["cam"])].append(centre_diff(a, b))
    ranges = {k: (min(v), max(v)) for k, v in pair.items()}
    return float(np.percentile(gaps, 99)), ranges


def time_ok(q, g, prior):
    """Scalar reference for the Range rule on one query-gallery pair."""
    window, ranges = prior
    d = centre_diff(q, g)
    r = ranges.get((q["cam"], g["cam"]))
    if r is None:  # camera pair never seen in training -> fall back to the global window
        return gap(q, g) <= window
    m = 10.0 + 0.25 * (r[1] - r[0])
    return r[0] - m <= d <= r[1] + m


def fit_kde(trk, keep_gid=None):
    """Per ordered camera pair: centre-time differences of the same vehicle (KDE samples) + global |gap| scale."""
    pair = collections.defaultdict(list)
    gaps = []
    for a in trk:
        for b in trk:
            if a["gid"] == b["gid"] and a["cam"] != b["cam"] and (keep_gid is None or a["gid"] in keep_gid):
                pair[(a["cam"], b["cam"])].append(centre_diff(a, b))
                gaps.append(gap(a, b))
    kde = {}
    for k, v in pair.items():
        v = np.array(v)
        h = max(3.0, 0.2 * v.std())
        peak = np.exp(-0.5 * ((v[:, None] - v[None]) / h) ** 2).sum(0).max()
        kde[k] = (v, h, peak)
    return kde, float(np.mean(gaps)) if gaps else 30.0


def log_prior(q, g, kde, eps=1e-3):
    """Scalar reference: log peak-normalised KDE density of the centre-time difference, in [log eps, 0]."""
    d = centre_diff(q, g)
    k = kde[0].get((q["cam"], g["cam"]))
    if k is None or len(k[0]) < 2:  # unseen pair: exponential in the temporal gap, scale from training
        return max(np.log(eps), -gap(q, g) / kde[1])
    samples, h, peak = k
    return float(np.log(np.exp(-0.5 * ((d - samples) / h) ** 2).sum() / peak + eps))


def _arrays(T):
    cam = np.array([t["cam"] for t in T])
    t0 = np.array([t["t0"] for t in T])
    t1 = np.array([t["t1"] for t in T])
    d = (t0 + t1)[None, :] / 2 - (t0 + t1)[:, None] / 2          # centre diff q(row) -> g(col)
    gp = np.maximum(0.0, np.maximum(t0[None, :] - t1[:, None], t0[:, None] - t1[None, :]))
    return cam, d, gp


def range_mask(T, prior):
    """Vectorised time_ok for all (query, gallery) pairs."""
    window, ranges = prior
    cam, d, gp = _arrays(T)
    ok = gp <= window
    for (a, b), (lo, hi) in ranges.items():
        rows, cols = np.where(cam == a)[0], np.where(cam == b)[0]
        if len(rows) and len(cols):
            m = 10.0 + 0.25 * (hi - lo)
            sub = d[np.ix_(rows, cols)]
            ok[np.ix_(rows, cols)] = (sub >= lo - m) & (sub <= hi + m)
    return ok


def log_prior_matrix(T, kde, eps=1e-3):
    """Vectorised log_prior for all (query, gallery) pairs."""
    pairs, scale = kde
    cam, d, gp = _arrays(T)
    LP = np.maximum(np.log(eps), -gp / scale)
    for (a, b), (samples, h, peak) in pairs.items():
        if len(samples) < 2:
            continue
        rows, cols = np.where(cam == a)[0], np.where(cam == b)[0]
        if len(rows) and len(cols):
            sub = d[np.ix_(rows, cols)]
            dens = np.exp(-0.5 * ((sub[..., None] - samples) / h) ** 2).sum(-1) / peak
            LP[np.ix_(rows, cols)] = np.log(dens + eps)
    return LP


# ── retrieval evaluation ────────────────────────────────────────────────────
def queries(T):
    """Indices of tracklets with a GT id and at least one same-id tracklet in another camera."""
    gid = np.array([t["gid"] for t in T])
    cam = np.array([t["cam"] for t in T])
    return [i for i in range(len(T)) if gid[i] >= 0 and ((gid == gid[i]) & (cam != cam[i])).any()]


def per_query(T, S, qidx):
    """Per-query hit@1, hit@5 and average precision over the other-camera gallery."""
    gid = np.array([t["gid"] for t in T])
    cam = np.array([t["cam"] for t in T])
    r1, r5, ap = [], [], []
    for i in qidx:
        v = np.where(cam != cam[i])[0]
        hits = (gid[v] == gid[i])[np.argsort(-S[i, v], kind="stable")]
        rk = np.where(hits)[0] + 1
        r1.append(float(hits[0]))
        r5.append(float(hits[:5].any()))
        ap.append(float(np.mean(np.arange(1, len(rk) + 1) / rk)))
    return np.array(r1), np.array(r5), np.array(ap)


def summarize(pq):
    r1, r5, ap = pq
    return dict(R1=float(r1.mean()), R5=float(r5.mean()), mAP=float(ap.mean()), n_queries=int(len(ap)))


def paired_ci(base, other, seed=0):
    """Mean difference other - base over queries and its 95% paired bootstrap interval."""
    diff = other - base
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (BOOTSTRAP, len(diff)))].mean(1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4)]


def vehicle_ci(qgid, base, others, seed=0):
    """Vehicle-ID cluster bootstrap of the mean query difference (other - base), paired across conditions.

    Each resample draws vehicle IDs with replacement and takes *all* queries of every drawn vehicle (with
    multiplicity). The same vehicle draws are used for every condition in `others`, so all conditions are
    compared on identical bootstrap samples. Returns {cond: [mean diff, 2.5%, 97.5%]} and the vehicle count.
    """
    vehicles, inv = np.unique(np.asarray(qgid), return_inverse=True)
    counts = np.bincount(inv, minlength=len(vehicles)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(vehicles), (BOOTSTRAP, len(vehicles)))
    mult = np.stack([np.bincount(d, minlength=len(vehicles)) for d in draws]).astype(float)  # (B, V)
    n_q = mult @ counts
    out = {}
    for cond, other in others.items():
        sums = np.bincount(inv, weights=other - base, minlength=len(vehicles))
        boots = (mult @ sums) / n_q
        out[cond] = [round(float((other - base).mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                     round(float(np.percentile(boots, 97.5)), 4)]
    return out, len(vehicles)


def add_vehicle_fields(rows_for_set, pq, qgid):
    """Write vehicle-level CIs (new fields) into the result rows of one model x set."""
    r1 = vehicle_ci(qgid, pq["none"][0], {c: pq[c][0] for c in ("range", "kde")})
    ap = vehicle_ci(qgid, pq["none"][2], {c: pq[c][2] for c in ("range", "kde")})
    for row in rows_for_set:
        row["n_vehicles"] = r1[1]
        if row["condition"] != "none":
            row["dR1_vehicle_lo"], row["dR1_vehicle_hi"] = r1[0][row["condition"]][1:]
            row["dmAP_vehicle_lo"], row["dmAP_vehicle_hi"] = ap[0][row["condition"]][1:]


def tune_lambda(model, train_trk):
    """KDE from half of the S04 vehicles (seed 0), lambda chosen by mAP on the other half."""
    T4, _ = load_set("S04_gt", model)
    g4 = sorted({t["gid"] for t in train_trk})
    half = set(np.random.default_rng(0).choice(g4, len(g4) // 2, replace=False).tolist())
    kde_half = fit_kde(train_trk, keep_gid=half)
    Tb = [t for t in T4 if t["gid"] not in half]
    Q = np.stack([t["wmean"] for t in Tb])
    LP = log_prior_matrix(Tb, kde_half)
    qb = queries(Tb)
    scores = {lam: summarize(per_query(Tb, Q @ Q.T + lam * LP, qb))["mAP"] for lam in LAMBDA_GRID}
    best = max(scores, key=scores.get)
    return best, dict(fit_vehicles=len(half), eval_vehicles=len(g4) - len(half), eval_tracklets=len(Tb),
                      eval_queries=len(qb), mAP_by_lambda={str(k): round(v, 4) for k, v in scores.items()},
                      lambda_best=best)


def frac(x):
    return round(float(np.mean(x)), 4) if np.size(x) else None


def ranking_changed(T, S_a, S_b, qidx):
    """Share of queries whose other-camera ranking (full order) / top-1 differs between two score matrices."""
    cam = np.array([t["cam"] for t in T])
    order, top1 = [], []
    for i in qidx:
        v = np.where(cam != cam[i])[0]
        a, b = v[np.argsort(-S_a[i, v], kind="stable")], v[np.argsort(-S_b[i, v], kind="stable")]
        order.append(not np.array_equal(a, b))
        top1.append(a[0] != b[0])
    return frac(order), frac(top1)


def prior_diagnostics(T, qidx, S0, ok, LP, lam, prior, kde):
    """How the S04 priors are applied to the evaluated S05 candidate pairs (query rows x other-camera gallery).

    Camera mapping: S04 and S05 use the same camera IDs for the same physical cameras, so a prior learned
    for the ordered pair (cA, cB) in S04 is applied to (cA, cB) in S05 by ID. Pairs with no S04 example
    (including every pair involving c010, which is not in S04) use the fallback rules.
    """
    gid = np.array([t["gid"] for t in T])
    cam = np.array([t["cam"] for t in T])
    s04_cams = {c for pair in prior[1] for c in pair}
    rows = np.zeros(len(T), bool)
    rows[qidx] = True
    cand = rows[:, None] & (cam[:, None] != cam[None, :])            # evaluated (query, candidate) pairs
    pos = cand & (gid[:, None] == gid[None, :])
    neg = cand & ~pos
    seen_range = np.zeros_like(cand)
    for (a, b) in prior[1]:
        seen_range |= (cam[:, None] == a) & (cam[None, :] == b)
    seen_kde = np.zeros_like(cand)
    for (a, b), (samples, _, _) in kde[0].items():
        if len(samples) >= 2:
            seen_kde |= (cam[:, None] == a) & (cam[None, :] == b)
    outside_s04 = np.isin(cam, sorted(s04_cams))
    involves_unknown_cam = ~(outside_s04[:, None] & outside_s04[None, :])
    cam_pairs = {(a, b) for a in set(cam[qidx]) for b in set(cam) if a != b}
    pen = ~ok
    adj = np.abs(lam * LP) > 1e-9
    r_order, r_top1 = ranking_changed(T, S0, S0 + np.where(ok, 0.0, RANGE_PENALTY), qidx)
    k_order, k_top1 = ranking_changed(T, S0, S0 + lam * LP, qidx)
    return dict(
        candidate_pairs=int(cand.sum()), positive_pairs=int(pos.sum()), negative_pairs=int(neg.sum()),
        ordered_camera_pairs_evaluated=len(cam_pairs),
        ordered_camera_pairs_with_S04_range=sum(p in prior[1] for p in cam_pairs),
        cameras_not_in_S04=sorted(set(cam) - s04_cams),
        share_candidates_with_learned_pair_prior=frac(seen_range[cand]),
        share_candidates_fallback=frac(~seen_range[cand]),
        share_candidates_fallback_camera_not_in_S04=frac((~seen_range & involves_unknown_cam)[cand]),
        share_candidates_fallback_pair_unseen_in_S04=frac((~seen_range & ~involves_unknown_cam)[cand]),
        share_positive_with_learned_pair_prior=frac(seen_range[pos]),
        share_candidates_with_learned_kde=frac(seen_kde[cand]),
        range_score_changed_all=frac(pen[cand]), range_score_changed_positive=frac(pen[pos]),
        range_score_changed_negative=frac(pen[neg]),
        range_penalised_by_learned_pair=frac((pen & seen_range)[cand]),
        range_penalised_by_fallback_window=frac((pen & ~seen_range)[cand]),
        range_queries_ranking_changed=r_order, range_queries_top1_changed=r_top1,
        kde_score_changed_all=frac(adj[cand]), kde_score_changed_positive=frac(adj[pos]),
        kde_mean_adjustment_positive=round(float((lam * LP)[pos].mean()), 4),
        kde_mean_adjustment_negative=round(float((lam * LP)[neg].mean()), 4),
        kde_queries_ranking_changed=k_order, kde_queries_top1_changed=k_top1,
        cosine_range_on_candidates=[round(float(S0[cand].min()), 4), round(float(S0[cand].max()), 4)])


def transfer_table(T, qidx, prior, train):
    """Per ordered camera pair of the evaluated candidates: what S04 learned vs what the evaluation set shows.

    observable_in_S04_s is the range of centre-time differences that S04 could record at all, given each
    camera's recording window (offset .. offset + (frames - 1) / FPS); S04 cameras record short, staggered
    windows, so some travel directions and durations cannot appear in the training data.
    """
    from tracklets import DATA, _kv, cam_fps, cam_offset
    framenum = _kv(os.path.join(DATA, "cam_framenum", f"{TRAIN_SCEN}.txt"))
    window = {c: (cam_offset(TRAIN_SCEN, c), cam_offset(TRAIN_SCEN, c) + (framenum[c] - 1) / cam_fps(TRAIN_SCEN, c))
              for c in framenum}
    n_train = collections.Counter((a["cam"], b["cam"]) for a in train for b in train
                                  if a["gid"] == b["gid"] and a["cam"] != b["cam"])
    by_pair = collections.defaultdict(list)
    for i in qidx:
        for j in range(len(T)):
            if T[j]["cam"] != T[i]["cam"] and T[j]["gid"] == T[i]["gid"]:
                by_pair[(T[i]["cam"], T[j]["cam"])].append((T[i], T[j]))
    rows = []
    for (a, b), pairs in sorted(by_pair.items()):
        d = np.array([centre_diff(q, g) for q, g in pairs])
        r = prior[1].get((a, b))
        row = dict(pair=f"{a}->{b}", positives=len(pairs), median_s=round(float(np.median(d)), 1),
                   p10_s=round(float(np.percentile(d, 10)), 1), p90_s=round(float(np.percentile(d, 90)), 1),
                   S04_examples=n_train.get((a, b), 0),
                   S04_range_s=[round(r[0], 1), round(r[1], 1)] if r else None,
                   rule="learned pair range" if r else "fallback: global gap window",
                   inside_range=round(float(np.mean([time_ok(q, g, prior) for q, g in pairs])), 3))
        if a in window and b in window:
            row["observable_in_S04_s"] = [round(window[b][0] - window[a][1], 1), round(window[b][1] - window[a][0], 1)]
        rows.append(row)
    return rows


def transfer_breakdown(T, qidx, prior, train):
    """Correct (query, candidate) pairs grouped by how much S04 evidence their camera pair has, and by
    whether their travel direction matches the direction seen in S04 (sign of the S04 range centre)."""
    n_train = collections.Counter((a["cam"], b["cam"]) for a in train for b in train
                                  if a["gid"] == b["gid"] and a["cam"] != b["cam"])
    groups = collections.defaultdict(list)
    direction = collections.defaultdict(list)
    for i in qidx:
        for j in range(len(T)):
            q, g = T[i], T[j]
            if g["cam"] == q["cam"] or g["gid"] != q["gid"]:
                continue
            key = (q["cam"], g["cam"])
            n = n_train.get(key, 0)
            bucket = "no S04 example" if n == 0 else "1 S04 example" if n == 1 else \
                "2-4 S04 examples" if n < 5 else "5+ S04 examples"
            ok = time_ok(q, g, prior)
            groups[bucket].append(ok)
            r = prior[1].get(key)
            if r is not None and (r[0] + r[1]) != 0:
                same = np.sign(centre_diff(q, g)) == np.sign((r[0] + r[1]) / 2)
                direction["same direction as S04" if same else "opposite direction to S04"].append(ok)
    out = lambda d: {k: dict(positive_pairs=len(v), inside_range=frac(v)) for k, v in sorted(d.items())}
    return dict(by_S04_examples=out(groups), by_direction=out(direction))


def time_only_transfer(prior):
    """Share of S05 same-vehicle GT pairs inside the S04 range (GT times only, no embeddings, no retrieval)."""
    from tracklets import SUBSET_CAMS
    out = {}
    for name, trk in [("S05_all_cameras_all_frames", gt_tracklet_times("S05")),
                      ("S05_subset_frames_1_1000", gt_tracklet_times("S05", SUBSET_CAMS, 1000))]:
        pairs = [(a, b) for a in trk for b in trk if a["gid"] == b["gid"] and a["cam"] != b["cam"]]
        learned = [(a, b) for a, b in pairs if (a["cam"], b["cam"]) in prior[1]]
        out[name] = dict(same_vehicle_pairs=len(pairs), with_learned_S04_range=len(learned),
                         inside_range=frac([time_ok(a, b, prior) for a, b in learned]))
    return out


# ── self-test: vectorised priors == scalar reference functions ──────────────
def self_test():
    rng = np.random.default_rng(1)
    train = gt_tracklet_times(TRAIN_SCEN)
    prior, kde = learn_range_prior(train), fit_kde(train)
    T = gt_tracklet_times("S05")
    T = [T[i] for i in rng.choice(len(T), 300, replace=False)]
    ok, LP = range_mask(T, prior), log_prior_matrix(T, kde)
    ok_ref = np.array([[time_ok(a, b, prior) for b in T] for a in T])
    lp_ref = np.array([[log_prior(a, b, kde) for b in T] for a in T])
    assert (ok == ok_ref).all(), "range mask mismatch"
    assert np.allclose(LP, lp_ref, atol=1e-9), f"log prior max err {np.abs(LP - lp_ref).max()}"
    # hand-checked time arithmetic: S04/c029 offset 125.788 s, 10 FPS -> frame 11 is 1 s later
    from tracklets import global_time
    assert abs(global_time("S04", "c029", 11) - 126.788) < 1e-9
    assert abs(global_time("S05", "c010", 1) - 0.0) < 1e-9
    print(f"self-test OK: {len(T)}x{len(T)} pairs, range and KDE matrices equal the scalar reference functions")


def add_vehicle_ci_to_results(path):
    """Add vehicle-level CIs to every stored model x set, without re-tuning or re-embedding.

    Per-query values are recomputed from the cached embeddings with the *stored* lambda; the run stops
    unless the recomputed R1/R5/mAP/n_queries and the query-level CIs equal the stored values exactly.
    Only new fields (n_vehicles, d*_vehicle_lo/hi) are written; nothing else changes.
    """
    res = json.load(open(path))
    train = gt_tracklet_times(TRAIN_SCEN)
    prior, kde = learn_range_prior(train), fit_kde(train)
    stored = res["priors"]
    if (stored["range"]["global_window_s"] != round(prior[0], 2) or stored["range"]["camera_pairs"] != len(prior[1])
            or stored["kde"]["camera_pairs"] != len(kde[0]) or stored["kde"]["mean_gap_s"] != round(kde[1], 2)):
        sys.exit("ERROR: S04 prior differs from the stored one")
    groups = collections.defaultdict(list)
    for r in res["results"]:
        groups[(r["model"], r["set"])].append(r)
    for (model, name), rows in groups.items():
        lam = res["lambda_tuning"][model]["lambda_best"]          # stored, not re-tuned
        T, _ = load_set(name, model)
        Q = np.stack([t["wmean"] for t in T])
        S0 = Q @ Q.T
        ok, LP = range_mask(T, prior), log_prior_matrix(T, kde)
        qidx = queries(T)
        pq = {"none": per_query(T, S0, qidx),
              "range": per_query(T, S0 + np.where(ok, 0.0, RANGE_PENALTY), qidx),
              "kde": per_query(T, S0 + lam * LP, qidx)}
        for r in rows:
            m = summarize(pq[r["condition"]])
            if any(m[k] != r[k] for k in ("R1", "R5", "mAP", "n_queries")):
                sys.exit(f"ERROR: {model}/{name}/{r['condition']} does not reproduce the stored metrics: {m}")
            if r["condition"] != "none":
                q1 = paired_ci(pq["none"][0], pq[r["condition"]][0])
                q2 = paired_ci(pq["none"][2], pq[r["condition"]][2])
                if q1 != [r["dR1"], r["dR1_lo"], r["dR1_hi"]] or q2 != [r["dmAP"], r["dmAP_lo"], r["dmAP_hi"]]:
                    sys.exit(f"ERROR: {model}/{name}/{r['condition']} query-level CI does not reproduce")
        add_vehicle_fields(rows, pq, [T[i]["gid"] for i in qidx])
        print(f"{model} {name}: metrics and query-level CIs reproduced; vehicle CIs added "
              f"({rows[0]['n_vehicles']} vehicles, {len(qidx)} queries)")
        for r in rows[1:]:
            print(f"  {r['condition']:5} dmAP {r['dmAP']:+.4f}  query [{r['dmAP_lo']:+.4f}, {r['dmAP_hi']:+.4f}]  "
                  f"vehicle [{r['dmAP_vehicle_lo']:+.4f}, {r['dmAP_vehicle_hi']:+.4f}] | dR1 {r['dR1']:+.4f}  "
                  f"query [{r['dR1_lo']:+.4f}, {r['dR1_hi']:+.4f}]  vehicle [{r['dR1_vehicle_lo']:+.4f}, "
                  f"{r['dR1_vehicle_hi']:+.4f}]")
    res["config"]["bootstrap_vehicle"] = VEHICLE_CI_DOC
    return res


VEHICLE_CI_DOC = ("vehicle-ID cluster bootstrap (fields d*_vehicle_lo/hi): 2,000 resamples, seed 0; each resample "
                  "draws vehicle IDs with replacement and includes all queries of each drawn vehicle; the same "
                  "draws are used for range and kde vs none (paired). Point estimates are the query-level means "
                  "(dR1, dmAP). Query-level intervals (dR1_lo/hi, dmAP_lo/hi, ci_unit = query) are kept unchanged.")


def compare_results(path_a, path_b):
    """Print metric differences (b - a) for every model x set x condition present in both result files."""
    a, b = json.load(open(path_a)), json.load(open(path_b))
    key = lambda r: (r["model"], r["set"], r["condition"])
    rb = {key(r): r for r in b["results"]}
    print(f"a = {path_a}\nb = {path_b}")
    for r in a["results"]:
        o = rb.get(key(r))
        if o is None:
            continue
        line = "  ".join(f"{m} {r[m]:.4f}->{o[m]:.4f} ({o[m] - r[m]:+.4f})" for m in ("R1", "R5", "mAP"))
        extra = "" if r["condition"] == "none" else f"  dmAP {r['dmAP']:+.4f}->{o['dmAP']:+.4f}"
        nq = "" if r["n_queries"] == o["n_queries"] else f"  QUERY COUNT DIFFERS {r['n_queries']} vs {o['n_queries']}"
        print(f"{r['model']:9} {r['set']:17} {r['condition']:5} {line}{extra}{nq}")
    for name in sorted(set(a.get("lambda_tuning", {})) | set(b.get("lambda_tuning", {}))):
        print(f"lambda_best {name}: a {a.get('lambda_tuning', {}).get(name, {}).get('lambda_best')} "
              f"b {b.get('lambda_tuning', {}).get(name, {}).get('lambda_best')}"
              f" | b run lambda_used {b.get('run', {}).get('lambda_used', {}).get(name)}")


def write_csv(rows):
    fields = ["model", "set", "scope", "eval_type", "condition", "n_queries", "n_vehicles", "R1", "R5", "mAP",
              "kde_lambda", "ci_unit", "dR1", "dR1_lo", "dR1_hi", "dmAP", "dmAP_lo", "dmAP_hi",
              "dR1_vehicle_lo", "dR1_vehicle_hi", "dmAP_vehicle_lo", "dmAP_vehicle_hi"]
    path = os.path.join(HERE, "results", "time_prior_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {os.path.relpath(path, HERE)}")


# ── main ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Defaults = the approved first run: one public model, one GT-based set.
    ap.add_argument("--models", nargs="+", default=["siglip2_b"], choices=sorted(MODELS))
    ap.add_argument("--sets", nargs="+", default=["S05_gt_f1000"], choices=EVAL_SETS)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "S05_results.json"))
    ap.add_argument("--overwrite", action="store_true", help="replace results of sets already in --out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--add-vehicle-ci", action="store_true",
                    help="add vehicle-level CIs to the stored results (no re-tuning, no re-embedding)")
    ap.add_argument("--cache-dir", default=None, help="cache root with the embeddings (default: cache/)")
    ap.add_argument("--frozen", default=os.path.join(HERE, "results", "S05_results.json"),
                    help="results file whose S04 prior, time check and lambda are used unchanged ('none' = tune "
                         "lambda on S04 again); the recomputed S04 tuning is recorded but not used")
    ap.add_argument("--compare-results", nargs=2, metavar=("A", "B"), help="print metric differences B - A")
    args = ap.parse_args()
    if args.compare_results:
        compare_results(*args.compare_results)
        return
    global CACHE
    if args.cache_dir:
        CACHE = os.path.abspath(args.cache_dir)
    if args.self_test:
        self_test()
        return
    if args.add_vehicle_ci:
        res = add_vehicle_ci_to_results(args.out)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
            f.write("\n")
        print(f"Wrote {os.path.relpath(args.out, HERE)}")
        if os.path.dirname(os.path.abspath(args.out)) == os.path.join(HERE, "results"):
            write_csv(res["results"])
        return

    train = gt_tracklet_times(TRAIN_SCEN)
    prior, kde = learn_range_prior(train), fit_kde(train)
    time_report = check_time(("S04", "S05"))
    if time_report["problems"]:
        sys.exit(f"ERROR: time-base check failed: {time_report['problems']}")

    frozen_ref = None
    if args.frozen and args.frozen != "none":
        if not os.path.exists(args.frozen):
            sys.exit(f"ERROR: frozen reference {args.frozen} not found; pass --frozen none to tune lambda on S04")
        frozen_ref = json.load(open(args.frozen))
        norm = lambda x: json.loads(json.dumps(x))
        for k, new in (("priors_range_window", round(prior[0], 2)), ("time_check", time_report)):
            ref = frozen_ref["priors"]["range"]["global_window_s"] if k == "priors_range_window" else frozen_ref[k]
            if norm(new) != ref:
                sys.exit(f"ERROR: {k} differs from the frozen reference {args.frozen}")
    rows, sets_info, lam_info, emb_info = [], {}, {}, {}
    lam_used = {}
    for model in args.models:
        if not os.path.exists(os.path.join(CACHE, "S04_gt", f"{model}.npy")):
            print(f"skip {model}: S04_gt embeddings missing (needed to tune the KDE weight)")
            continue
        lam_tuned, lam_info[model] = tune_lambda(model, train)
        if frozen_ref is not None:
            if model not in frozen_ref.get("lambda_tuning", {}):
                sys.exit(f"ERROR: no frozen lambda for {model} in {args.frozen}; pass --frozen none to tune it")
            lam = frozen_ref["lambda_tuning"][model]["lambda_best"]
        else:
            lam = lam_tuned
        lam_used[model] = lam
        print(f"{model}: lambda used {lam} ({'frozen from ' + args.frozen if frozen_ref else 'tuned on S04'}); "
              f"recomputed S04 tuning picks {lam_tuned} (mAP {lam_info[model]['mAP_by_lambda']})")
        for name in args.sets:
            if not os.path.exists(os.path.join(CACHE, name, f"{model}.npy")):
                print(f"skip {model}/{name}: embeddings missing")
                continue
            T, index = load_set(name, model)
            emb_info[f"{name}/{model}"] = json.load(open(os.path.join(CACHE, name, f"{model}.json")))
            Q = np.stack([t["wmean"] for t in T])
            S0 = Q @ Q.T
            ok, LP = range_mask(T, prior), log_prior_matrix(T, kde)
            qidx = queries(T)
            pq = {"none": per_query(T, S0, qidx),
                  "range": per_query(T, S0 + np.where(ok, 0.0, RANGE_PENALTY), qidx),
                  "kde": per_query(T, S0 + lam * LP, qidx)}
            if name not in sets_info:
                sets_info[name] = dict(
                    scope=SCOPE[name], eval_type="predicted" if SETS[name]["source"] != "gt" else "gt",
                    **{k: SETS[name][k] for k in ("scen", "source", "cams", "max_frame")},
                    tracklets=len(T), labelled_tracklets=sum(t["gid"] >= 0 for t in T),
                    cameras_used=sorted({t["cam"] for t in T}), queries=len(qidx),
                    crops=sum(len(t["crops"]) for t in index["tracklets"]),
                    predicted_filter=index.get("predicted_filter"),
                    prior_diagnostics=prior_diagnostics(T, qidx, S0, ok, LP, lam, prior, kde),
                    prior_transfer_breakdown=transfer_breakdown(T, qidx, prior, train),
                    prior_transfer_by_camera_pair=transfer_table(T, qidx, prior, train))
            set_rows = []
            for cond in CONDITIONS:
                m = summarize(pq[cond])
                row = dict(model=model, set=name, scope=SCOPE[name], eval_type=sets_info[name]["eval_type"],
                           condition=cond, **m, kde_lambda=lam if cond == "kde" else None,
                           ci_unit=CI_UNIT if cond != "none" else None)
                if cond != "none":
                    row["dR1"], row["dR1_lo"], row["dR1_hi"] = paired_ci(pq["none"][0], pq[cond][0])
                    row["dmAP"], row["dmAP_lo"], row["dmAP_hi"] = paired_ci(pq["none"][2], pq[cond][2])
                rows.append(row)
                set_rows.append(row)
                print(f"  {model:9} {name:17} {cond:5}  R1 {m['R1']:.3f}  R5 {m['R5']:.3f}  mAP {m['mAP']:.3f}"
                      f"  (n={m['n_queries']})" + (f"  dmAP {row['dmAP']:+.4f} [{row['dmAP_lo']:+.4f}, "
                                                   f"{row['dmAP_hi']:+.4f}]" if cond != "none" else ""))
            add_vehicle_fields(set_rows, pq, [T[i]["gid"] for i in qidx])

    result = dict(
        scenario="S05", prior_training_scenario=TRAIN_SCEN,
        description="Section 9.3.6 travel-time priors for track-to-track vehicle retrieval on CityFlowV2 S05; "
                    "priors learned from S04 GT only",
        config=dict(
            conditions={"none": "cosine similarity only",
                        "range": f"camera-pair travel-time range from S04 GT, margin 10 s + 25% of the range; "
                                 f"unseen pairs use the global 99th-percentile gap window; out-of-range "
                                 f"candidates get {RANGE_PENALTY} (pushed down, not removed)",
                        "kde": "cosine + lambda * log(peak-normalised camera-pair KDE density + 1e-3); "
                               "bandwidth max(3 s, 0.2 std); unseen pairs use -gap / mean S04 gap; lambda tuned "
                               "on S04 (KDE on half of the vehicles, mAP on the other half, seed 0)"},
            lambda_grid=list(LAMBDA_GRID),
            lambda_selection="S04 only: KDE fitted on half of the S04 vehicles (seed 0), lambda = argmax mAP on "
                             "the other half; no S05 label is used to choose any setting",
            range_semantics=f"rank-down, not removal: out-of-range candidates get {RANGE_PENALTY} added to a "
                            "cosine score in [-1, 1], so they all fall below every in-range candidate but stay "
                            "in the ranked list and still count toward AP",
            camera_mapping="S04 and S05 share camera IDs c016-c029, c033-c036 (same physical cameras); the "
                           "ordered pair (cA, cB) learned in S04 is applied to (cA, cB) in S05 by ID. S05/c010 "
                           "is not in S04 (it comes from S03), so its pairs always use the fallback", retrieval="track -> track, other-camera gallery, box-area weighted "
                                                    "mean of up to 10 crops per tracklet",
            travel_time="centre-time difference; time = cam_timestamp offset + (frame - 1) / FPS",
            bootstrap=f"{BOOTSTRAP} paired resamples over queries, seed 0, 95% percentile interval",
            bootstrap_vehicle=VEHICLE_CI_DOC,
            bootstrap_unit="query: one labelled tracklet with a correct match in another camera; the same "
                           "resampled queries are used for both conditions (paired). Queries are not independent "
                           "(one vehicle gives one query per camera it appears in), so the interval may be too "
                           "narrow; it is not a vehicle-level interval",
            scope={"small": "S05_gt_f1000: 6 cameras x frames 1-1000", "full": "S05_gt: all 19 cameras, all frames"},
            models={m: MODELS[m][0] for m in args.models},
            source=SOURCE_SETTINGS),
        time_check=time_report,
        priors=dict(range=dict(global_window_s=round(prior[0], 2), camera_pairs=len(prior[1]),
                               camera_pairs_by_examples=dict(sorted(collections.Counter(
                                   min(n, 5) for n in collections.Counter(
                                       (a["cam"], b["cam"]) for a in train for b in train
                                       if a["gid"] == b["gid"] and a["cam"] != b["cam"]).values()).items())),
                               note="key 5 = five or more examples; a pair with one example gets a range of "
                                    "width 0, i.e. only the +/- 10 s margin"),
                    kde=dict(camera_pairs=len(kde[0]), mean_gap_s=round(kde[1], 2)),
                    training_tracklets=len(train), training_vehicles=len({t["gid"] for t in train}),
                    time_only_transfer_to_S05=time_only_transfer(prior)),
        lambda_tuning=lam_info, embeddings=emb_info, sets=sets_info, results=rows,
        run=dict(git=git_state(), cache_dir=os.path.relpath(CACHE, HERE), lambda_used=lam_used,
                 frozen_from=os.path.relpath(args.frozen, HERE) if frozen_ref is not None else None,
                 lambda_recomputed_on_these_S04_embeddings={m: v["lambda_best"] for m, v in lam_info.items()}))
    if frozen_ref is not None and json.loads(json.dumps(result["priors"])) != frozen_ref["priors"]:
        sys.exit(f"ERROR: S04 prior block differs from the frozen reference {args.frozen}; not writing")
    if os.path.exists(args.out):
        old = json.load(open(args.out))
        # settings are frozen: the recomputed S04 prior, lambda tuning and time check must equal the stored ones
        frozen = [("priors", result["priors"], old.get("priors")), ("time_check", time_report, old.get("time_check"))]
        frozen += [(f"lambda_tuning/{m}", v, old.get("lambda_tuning", {}).get(m)) for m, v in lam_info.items()
                   if m in old.get("lambda_tuning", {})]
        norm = lambda x: json.loads(json.dumps(x))  # compare as stored (JSON turns int keys into strings)
        changed = [k for k, new, prev in frozen if prev is not None and norm(new) != prev]
        if changed:
            sys.exit(f"ERROR: frozen settings differ from {args.out}: {changed}; not writing")
        clash = [n for n in sets_info if n in old.get("sets", {})]
        if clash and not args.overwrite:
            sys.exit(f"ERROR: {args.out} already has results for {clash}; pass --overwrite to replace them")
        keep_rows = [r for r in old.get("results", []) if r["set"] not in sets_info]
        for r in keep_rows:  # label older rows without changing any value
            r.setdefault("scope", SCOPE.get(r["set"]))
            r.setdefault("ci_unit", CI_UNIT if r["condition"] != "none" else None)
        for n, info in old.get("sets", {}).items():
            if n not in sets_info:
                info.setdefault("scope", SCOPE.get(n))
                sets_info[n] = info
        for k, v in old.get("embeddings", {}).items():
            emb_info.setdefault(k, v)
        for m, v in old.get("lambda_tuning", {}).items():
            lam_info.setdefault(m, v)
        rows = keep_rows + rows
        order = {n: i for i, n in enumerate(["S05_gt_f1000", "S05_gt", "S05_botsort_f1000"])}
        rows.sort(key=lambda r: (r["model"], order.get(r["set"], 9), CONDITIONS.index(r["condition"])))
        result.update(results=rows, sets=dict(sorted(sets_info.items(), key=lambda kv: order.get(kv[0], 9))),
                      embeddings=emb_info, lambda_tuning=lam_info)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Wrote {os.path.relpath(args.out, HERE)}")
    if os.path.dirname(os.path.abspath(args.out)) == os.path.join(HERE, "results"):
        write_csv(rows)


if __name__ == "__main__":
    main()
