"""Linking quality and suggestion quality of every setting of the pre-registered grid on S02, the baselines without
linking, the selection rule, the effect of a threshold, examples, and the selected linking written into a copy of the
index. CPU only: reads the index and the cached query embeddings of experiments/detector_tracker_search; imports neither
torch nor a model. One command re-runs the whole S02 analysis, including the figures:

  uv run python evaluate.py                       # -> results/eval.json, results/settings.json, results/figures/, cache/indexes/...
  uv run python evaluate.py --threshold 0.5       # the same with a "Not found" threshold (default: the index manifest's)
  uv run python evaluate.py --rerun xcam_dba      # re-run with the final scoring (README, Section 2.8) -> results/xcam_dba/, ...

Every query is scored with vehicle_search.search.score() (the matching method of the index manifest) and every suggestion
is produced by vehicle_search.suggest.suggest() with the query's camera excluded, so that a change of the scoring changes
the results as it changes the demo. Protocol and selection rule: README.md, Section 2, and common.py.

Diagnostics added after the first results (they change no result and not the rule): the rule under bootstrap seeds 1 to
20, and the time gaps between the sightings of one GT vehicle. The examples of Section 7 are chosen by pick_examples().
"""
import argparse
import collections
import dataclasses
import json
import multiprocessing
import os
import shutil
import time

import numpy as np

import common
from vehicle_search import link, search, suggest
from vehicle_search.index import load_index

SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # evaluation thresholds of Section 6
DIAG_SEEDS = 20  # diagnostic: the rule under bootstrap seeds 1 to 20
FIELDS = ("p", "r", "f1", "maj", "p_lab", "f1_lab", "n", "cams")  # per-query values of one timeline
D = {}  # data shared with the worker processes (fork)


# ── metrics ─────────────────────────────────────────────────────────────────────────────────────────────────────
def timeline_metrics(rows, qgid, n_correct):
    """Values of one timeline (sighting rows) for a query whose vehicle has n_correct correct sightings in the other
    cameras. An empty timeline scores 0 everywhere."""
    lab = D["lab"]
    if len(rows) == 0:
        return dict.fromkeys(FIELDS, 0.0)
    lr = lab[rows]
    c = int((lr == qgid).sum())
    p = c / len(rows)
    r = c / n_correct if n_correct else 0.0
    labelled = lr[lr >= 0]
    p_lab = c / len(labelled) if len(labelled) else 0.0
    cnt = collections.Counter(labelled.tolist())
    top = max(cnt.values()) if cnt else 0
    maj = bool(cnt.get(int(qgid), 0) == top > 0 and sum(v == top for v in cnt.values()) == 1)
    return dict(p=p, r=r, f1=f1(p, r), maj=float(maj), p_lab=p_lab, f1_lab=f1(p_lab, r), n=float(len(rows)),
                cams=float(len({D["cam"][x] for x in rows})))


def f1(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def first_and_best(timelines, qgid, n_correct):
    """Metrics of the first timeline, of the best of the first three (highest F1, ties: earlier; majority: any), and
    whether a timeline is offered."""
    ms = [timeline_metrics(np.asarray(t, int), qgid, n_correct) for t in timelines[:common.TOP_K]]
    first = ms[0] if ms else dict.fromkeys(FIELDS, 0.0)
    if ms:
        b = max(range(len(ms)), key=lambda i: (ms[i]["f1"], -i))
        best = dict(ms[b], maj=float(any(m["maj"] for m in ms)))
    else:
        best = dict.fromkeys(FIELDS, 0.0)
    return first, best, float(bool(ms))


def linking_quality(g):
    """Query-independent quality of a linking on the labelled sightings (README, Section 2.5)."""
    lab = D["lab"]
    L = np.flatnonzero(lab >= 0)
    gl, vl = g[L], lab[L]
    same_g, same_v = gl[:, None] == gl[None], vl[:, None] == vl[None]
    iu = np.triu_indices(len(L), 1)
    tp, pred, true = int((same_g & same_v)[iu].sum()), int(same_g[iu].sum()), int(same_v[iu].sum())
    pp = tp / pred if pred else None
    pr = tp / true
    s = (same_g & same_v).sum(1)  # the sighting itself included
    bp, br = float(np.mean(s / same_g.sum(1))), float(np.mean(s / same_v.sum(1)))
    exact = exact_strict = 0
    vehicles = np.unique(vl)
    for v in vehicles:
        gs = np.unique(gl[vl == v])
        if len(gs) == 1 and (vl[gl == gs[0]] == v).all():
            exact += 1
            exact_strict += int((lab[g == gs[0]] >= 0).all())
    U = np.flatnonzero(lab < 0)
    labelled_groups = set(gl.tolist())
    _, size = np.unique(g, return_counts=True)
    cams = collections.defaultdict(set)
    for r, x in enumerate(g.tolist()):
        cams[x].add(D["cam"][r])
    return dict(pairwise_precision=pp, pairwise_recall=pr, pairwise_f1=f1(pp or 0.0, pr), predicted_pairs=pred, true_pairs=true,
                bcubed_precision=bp, bcubed_recall=br, bcubed_f1=f1(bp, br), vehicles=int(len(vehicles)),
                vehicles_exact=exact, vehicles_exact_share=exact / len(vehicles), vehicles_exact_without_unlabelled=exact_strict,
                unlabelled=int(len(U)), unlabelled_attached=int(sum(g[u] in labelled_groups for u in U)),
                groups=int(len(size)), singletons=int((size == 1).sum()), largest_group=int(size.max()),
                groups_with_several_cameras=int(sum(len(c) > 1 for c in cams.values())))


# ── settings ────────────────────────────────────────────────────────────────────────────────────────────────────
def run_linking(lk):
    """One linking of the grid: its quality and the per-query values of its suggestions under the three group scores."""
    idx, S, qcam, qgid, ncor, t = D["idx"], D["S"], D["qcam"], D["qgid"], D["ncor"], D["threshold"]
    g = link.link(idx, lk["method"], lk["threshold"], lk["k"], common.gate(lk))
    linked = dataclasses.replace(idx, groups=g)
    per = {}
    for gs in common.GROUP_SCORES:
        vals = {f"first_{k}": [] for k in FIELDS} | {f"best_{k}": [] for k in FIELDS} | {"offered": []}
        for q in range(len(S)):
            res = suggest.suggest(linked, S[q], top_k=common.TOP_K, threshold=t, exclude_cameras=[qcam[q]], group_score=gs)
            first, best, off = first_and_best([s.rows for s in res.suggestions], qgid[q], ncor[q])
            for k in FIELDS:
                vals[f"first_{k}"].append(first[k])
                vals[f"best_{k}"].append(best[k])
            vals["offered"].append(off)
        per[gs] = {k: np.array(v) for k, v in vals.items()}
    return linking_quality(g), per


def baselines(S, qcam, qgid, ncor, cam, t, taus):
    """Per-query values of the baselines without linking for an evaluation threshold t (None: no cut): the threshold
    timeline for every tau, the best hit per other camera, the first hit."""
    out = {}

    def collect(name, timelines):
        vals = collections.defaultdict(list)
        for q, tl in enumerate(timelines):
            first, best, off = first_and_best([tl] if len(tl) else [], qgid[q], ncor[q])
            for k in FIELDS:
                vals[f"first_{k}"].append(first[k])
                vals[f"best_{k}"].append(best[k])
            vals["offered"].append(off)
        out[name] = {k: np.array(v) for k, v in vals.items()}
    cut = -np.inf if t is None else t
    other = [np.flatnonzero(cam != qcam[q]) for q in range(len(S))]
    for tau in taus:
        collect(("tau", tau), [o[S[q, o].astype(np.float64) >= max(tau, cut)] for q, o in enumerate(other)])
    per_cam, first = [], []
    for q, o in enumerate(other):
        tl = []
        for c in sorted(set(cam[o].tolist())):
            rows = o[cam[o] == c]
            r = rows[np.argsort(-S[q, rows], kind="stable")[0]]
            if float(S[q, r]) >= cut:  # float32 score compared in double precision, as in search and suggest
                tl.append(int(r))
        per_cam.append(tl)
        r = o[np.argsort(-S[q, o], kind="stable")[0]]
        first.append([int(r)] if float(S[q, r]) >= cut else [])
    collect("best_per_camera", per_cam)
    collect("first_hit", first)
    return out


# ── summaries ───────────────────────────────────────────────────────────────────────────────────────────────────
def ci(x, W):
    m = (W @ x) / W.sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def diff(x, y, W):
    lo, hi = common.paired_ci(x, y, W)
    return dict(diff=float(x.mean() - y.mean()), ci=[lo, hi], significant=bool(lo > 0 or hi < 0))


def summary(v, prim, W, full=True):
    """Aggregate metrics of one setting or baseline: primary population (queries with a correct sighting in another
    camera) and the queries without one."""
    out = dict(primary=float(v["first_f1"][prim].mean()))
    if full:
        out["primary_ci"] = ci(v["first_f1"][prim], W)
        for k in ("first_p", "first_r", "first_maj", "first_p_lab", "first_f1_lab", "first_n", "first_cams",
                  "best_p", "best_r", "best_f1", "best_maj"):
            out[k] = float(v[k][prim].mean())
        for k in ("first_maj", "best_f1", "best_maj"):
            out[f"{k}_ci"] = ci(v[k][prim], W)
        out["offered_without_correct"] = int(v["offered"][~prim].sum())
        out["queries_without_correct"] = int((~prim).sum())
    return out


def example(linked, S, q, qcam, qgid, lab, t, gs):
    res = suggest.suggest(linked, S[q], top_k=common.TOP_K, threshold=t, exclude_cameras=[qcam[q]], group_score=gs)
    rows = []
    for s in res.suggestions:
        lr = lab[s.rows]
        rows.append(dict(rank=s.rank, group=s.group, camera_path=s.camera_path, num_sightings=s.num_sightings, num_cameras=s.num_cameras,
                         start_time=s.start_time, end_time=s.end_time, mean_similarity=s.mean_similarity, score=s.score,
                         correct=int((lr == qgid[q]).sum()), labels=[int(x) for x in lr],
                         sightings=[dict(sighting_id=h.sighting_id, camera=h.camera, start_time=h.start_time, end_time=h.end_time,
                                         score=h.score, search_rank=h.rank, label=int(lab[h.row])) for h in s.sightings]))
    return dict(query=int(q), camera=str(qcam[q]), vehicle=int(qgid[q]), correct_in_other_cameras=int(D["ncor"][q]),
                suggestions=rows)


# ── main ────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", default=common.SOURCE_INDEX, help="S02 index with gt_labels.json (default: the index of detector_tracker_search)")
    ap.add_argument("--queries", default=common.QUERIES, help="query embeddings (q_emb, q_cam, q_gid)")
    ap.add_argument("--threshold", default="manifest", help="evaluation threshold: a number, 'none' or 'manifest' (default)")
    ap.add_argument("--out", default=None, help="result directory (default: results/)")
    ap.add_argument("--linked-index", default=None, help="copy of the index with the selected linking (default: cache/indexes/<index "
                    "name> for results/, cache/indexes/<name of --out> otherwise)")
    ap.add_argument("--rerun", choices=[n for n, _ in common.RERUNS], default=None,
                    help="a re-run of README Section 2.8: sets --index, --threshold and --out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    if args.rerun:
        args.index, args.threshold, args.out = common.FINAL_INDEX, dict(common.RERUNS)[args.rerun], os.path.join(common.OUT, args.rerun)
    out_dir = os.path.abspath(args.out) if args.out else common.OUT
    linked_path = args.linked_index or (common.LINKED_INDEX if out_dir == common.OUT else os.path.join(common.CACHE, "indexes", os.path.basename(out_dir)))
    src, dst = os.path.realpath(args.index), os.path.realpath(linked_path)
    if dst == src or src.startswith(dst + os.sep) or dst.startswith(src + os.sep):
        ap.error("--linked-index must lie outside the evaluated index (it is deleted and replaced by a copy of the index)")
    t0 = time.time()
    idx = load_index(args.index)
    labels = json.load(open(os.path.join(args.index, "gt_labels.json")))["labels"]
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    cam = np.array([s["camera"] for s in idx.sightings])
    Z = np.load(args.queries)
    Q, qcam, qgid = Z["q_emb"], [str(c) for c in Z["q_cam"]], Z["q_gid"].astype(int)
    qmeta = json.load(open(os.path.join(common.DTS, "results", "queries.json")))
    emb = idx.manifest["config"]["embedder"]
    assert emb["checkpoint_sha256"] == qmeta["embedder"]["checkpoint_sha256"], "queries and index use different embedders"
    assert len(Q) == 450 and idx.manifest["scenarios"] == [common.SCENARIO]
    vehicles = np.unique(qgid)
    assert len(vehicles) == 145
    thr = args.threshold.lower()
    t = (idx.manifest["threshold"] if thr == "manifest" else None if thr == "none" else float(thr))
    S = search.score(Q, idx)  # [450, N], the matching method of the manifest
    ncor = np.array([int(((cam != qcam[q]) & (lab == qgid[q])).sum()) for q in range(len(Q))])
    prim = ncor > 0
    W = common.bootstrap_weights(vehicles, qgid[prim])
    D.update(idx=idx, lab=lab, cam=cam, S=S, qcam=qcam, qgid=qgid, ncor=ncor, threshold=t)
    print(f"{len(Q)} queries, {int(prim.sum())} with a correct sighting in another camera; threshold {t}", flush=True)

    # every linking of the grid (parallel over linkings; the worker processes inherit D)
    lks = common.linkings()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        out = pool.map(run_linking, lks, chunksize=4)
    print(f"{len(lks)} linkings evaluated in {time.time() - t0:.0f} s", flush=True)
    sets = common.settings()
    per = {common.name(s): out[i // len(common.GROUP_SCORES)][1][s["group_score"]] for i, s in enumerate(sets)}
    quality = {common.linking_name(lk): out[i][0] for i, lk in enumerate(lks)}
    F = np.stack([per[common.name(s)]["first_f1"][prim] for s in sets], 1)

    # selection rule (README, Section 2.6)
    sel = common.select(sets, F, W)
    best, chosen = sets[sel["best"]], sets[sel["chosen"]]
    cand = [sets[i] for i in sel["candidates"]]
    print("best:", common.name(best), f"{sel['metric'][sel['best']]:.4f}", "| chosen:", common.name(chosen),
          f"{sel['metric'][sel['chosen']]:.4f}", f"| {len(cand)} candidates", flush=True)

    # diagnostics added after the first results (they change no result and not the rule): the rule's outcome under other
    # bootstrap seeds, and the time gaps between the sightings of one GT vehicle
    seeds = {}
    for seed in range(1, DIAG_SEEDS + 1):
        r = common.select(sets, F, common.bootstrap_weights(vehicles, qgid[prim], seed=seed))
        seeds[seed] = dict(chosen=common.name(sets[r["chosen"]]), best=common.name(sets[r["best"]]), candidates=len(r["candidates"]))
    diagnostics = dict(added_after_first_results=True, rule_under_other_seeds=seeds,
                       rule_under_other_seeds_counts=dict(collections.Counter(v["chosen"] for v in seeds.values()).most_common()),
                       gt_time_gaps=gt_time_gaps(idx, lab))

    # baselines without linking
    B = baselines(S, qcam, qgid, ncor, cam, t, common.BASELINE_TAUS)
    tau_curve = {f"{tau:.2f}": float(B[("tau", tau)]["first_f1"][prim].mean()) for tau in common.BASELINE_TAUS}
    top = max(tau_curve.values())
    tau = max(tau for tau in common.BASELINE_TAUS if tau_curve[f"{tau:.2f}"] == top)
    base = {"threshold_timeline": B[("tau", tau)], "best_per_camera": B["best_per_camera"], "first_hit": B["first_hit"]}

    # results of every setting (compact) and of the selected and best settings and baselines (full)
    settings_out = []
    for i, s in enumerate(sets):
        v = per[common.name(s)]
        settings_out.append(dict(name=common.name(s), **s, primary=float(sel["metric"][i]), ci_vs_best=[float(x) for x in sel["ci_vs_best"][i]],
                                 candidate=i in sel["candidates"], best_of_three_f1=float(v["best_f1"][prim].mean()),
                                 first_majority=float(v["first_maj"][prim].mean()), first_precision=float(v["first_p"][prim].mean()),
                                 first_recall=float(v["first_r"][prim].mean())))
    vs = per[common.name(chosen)]
    res = dict(scenario=common.SCENARIO, index=os.path.basename(os.path.normpath(args.index)), rerun=args.rerun, matching=idx.manifest["matching"],
               threshold=t, threshold_source=thr, queries=int(len(Q)), queries_with_correct=int(prim.sum()), vehicles=int(len(vehicles)),
               sightings=int(len(idx)), labelled=int((lab >= 0).sum()), boot=common.BOOT, seed=common.SEED, rule=common.RULE,
               grid=dict(methods=list(common.METHODS), ks=list(common.KS), thresholds=list(common.THRESHOLDS),
                         gaps=list(common.GAPS), group_scores=list(common.GROUP_SCORES), linkings=len(lks), settings=len(sets)),
               selection=dict(best=common.name(best), chosen=common.name(chosen), chosen_setting=chosen, best_setting=best,
                              candidates=len(cand), candidates_without_gate=sum(s["gap"] is None for s in cand),
                              candidates_components_without_gate=sum(s["gap"] is None and s["method"] == "components" for s in cand),
                              candidate_thresholds_components_without_gate=sorted({s["threshold"] for s in cand if s["gap"] is None
                                                                                   and s["method"] == "components"}),
                              chosen_minus_best=diff(vs["first_f1"][prim], per[common.name(best)]["first_f1"][prim], W),
                              best_per_method=[common.name(s) for s in best_of_groups(sets, sel["metric"])]),
               settings_summary={}, baselines={}, comparison={}, linking_quality=quality, diagnostics=diagnostics)
    for name in dict.fromkeys([common.name(chosen), common.name(best)] + [common.name(s) for s in best_of_groups(sets, sel["metric"])]):
        res["settings_summary"][name] = summary(per[name], prim, W)
    for name, v in base.items():
        res["baselines"][name] = summary(v, prim, W)
    res["baselines"]["threshold_timeline"]["tau"] = tau
    res["baselines"]["threshold_timeline"]["tau_curve"] = tau_curve
    for name, v in base.items():
        res["comparison"][name] = {k: diff(vs[k][prim], v[k][prim], W) for k in ("first_f1", "first_p", "first_r", "first_maj", "best_f1", "best_maj")}
    # quality of the selected linking against the best linking of each method (by the primary metric), for Section 4
    res["linking_quality_rows"] = {common.linking_name(s): quality[common.linking_name(s)] for s in best_of_groups(sets, sel["metric"])}

    # effect of an evaluation threshold (Section 6): the selected setting and the baselines (tau fixed)
    sweep = {}
    if t is None:
        linked = dataclasses.replace(idx, groups=link.link(idx, chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen)))
        for tt in SWEEP:
            D["threshold"] = tt
            vals = collections.defaultdict(list)
            for q in range(len(Q)):
                r = suggest.suggest(linked, S[q], top_k=common.TOP_K, threshold=tt, exclude_cameras=[qcam[q]], group_score=chosen["group_score"])
                first, best_, off = first_and_best([s.rows for s in r.suggestions], qgid[q], ncor[q])
                vals["first_f1"].append(first["f1"])
                vals["offered"].append(off)
            Bt = baselines(S, qcam, qgid, ncor, cam, tt, (tau,))
            row = dict(selected=float(np.mean(np.array(vals["first_f1"])[prim])), selected_offered_without_correct=int(np.array(vals["offered"])[~prim].sum()),
                       selected_no_suggestion=int((~np.array(vals["offered"], bool))[prim].sum()))
            for name, key in (("threshold_timeline", ("tau", tau)), ("best_per_camera", "best_per_camera"), ("first_hit", "first_hit")):
                row[name] = float(Bt[key]["first_f1"][prim].mean())
            sweep[f"{tt:.1f}"] = row
        D["threshold"] = t
    res["threshold_sweep"] = sweep

    # the selected linking, written into a copy of the index, and the examples of Section 7
    if os.path.exists(linked_path):
        shutil.rmtree(linked_path)
    shutil.copytree(args.index, linked_path)
    if "linking" in load_index(linked_path).manifest:
        link.remove_linking(linked_path)
    g = link.link(load_index(linked_path), chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen))
    linked = link.write_linking(linked_path, g, chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen), chosen["group_score"])
    assert np.array_equal(linked.groups, link.link(idx, chosen["method"], chosen["threshold"], chosen["k"], common.gate(chosen)))
    res["linked_index"] = dict(path=os.path.relpath(linked_path, common.EXP), linking=linked.manifest["linking"], summary=link.summary(linked))
    # the stored linking reproduces the evaluated per-query values (suggest() with the manifest's group score)
    check = [first_and_best([s.rows for s in suggest.suggest(linked, S[q], top_k=common.TOP_K, threshold=t, exclude_cameras=[qcam[q]]).suggestions],
                            qgid[q], ncor[q])[0]["f1"] for q in range(len(Q))]
    assert np.array_equal(np.array(check), vs["first_f1"]), "the stored linking does not reproduce the evaluated suggestions"
    res["examples"] = [example(linked, S, q, qcam, qgid, lab, t, chosen["group_score"]) for q in pick_examples(vs, prim, ncor)]
    res["seconds"] = round(time.time() - t0, 1)
    print("saved", common.save_json(res, "eval.json", out=out_dir))
    print("saved", common.save_json(dict(settings=settings_out), "settings.json", indent=None, out=out_dir))
    per_q = dict(queries=[dict(camera=c, vehicle=int(v), correct_in_other_cameras=int(n)) for c, v, n in zip(qcam, qgid, ncor)],
                 selected={k: [round(float(x), 6) for x in v] for k, v in vs.items()},
                 baselines={n: {k: [round(float(x), 6) for x in v[k]] for k in ("first_f1", "best_f1", "first_maj")} for n, v in base.items()})
    print("saved", common.save_json(per_q, "per_query.json", indent=None, out=out_dir))
    if not args.no_figures:
        import plot_results
        plot_results.main(out_dir)


def best_of_groups(sets, metric):
    """The best setting (primary metric; ties: the rule's preference) of each method (mutual k-NN per k), with and
    without a time gate."""
    groups = collections.defaultdict(list)
    for i, s in enumerate(sets):
        groups[(s["method"], s["k"], s["gap"] is None)].append(i)
    out = []
    for key in sorted(groups, key=lambda k: (common.METHODS.index(k[0]), k[1] or 0, not k[2])):
        i = min(groups[key], key=lambda i: (-metric[i], common.preference(sets[i], metric[i])))
        out.append(sets[i])
    return out


def gt_time_gaps(idx, lab):
    """Gaps between the time-consecutive labelled sightings of each GT vehicle (gap to the latest end so far; 0 when they
    overlap), and the time span of each vehicle."""
    gaps, spans = [], []
    for v in np.unique(lab[lab >= 0]):
        m = sorted((idx.sightings[r] for r in np.flatnonzero(lab == v)), key=lambda s: (s["start_time"], s["end_time"]))
        reach = m[0]["end_time"]
        for s in m[1:]:
            gaps.append(max(0.0, s["start_time"] - reach))
            reach = max(reach, s["end_time"])
        spans.append(reach - m[0]["start_time"])
    gaps = np.array(gaps)
    return dict(gaps=int(len(gaps)), share_at_most={f"{g:g}": float(np.mean(gaps <= g)) for g in common.GAPS[1:]},
                above_10=int((gaps > 10).sum()), max=float(gaps.max()), vehicle_span_median=float(np.median(spans)),
                vehicle_span_max=float(np.max(spans)))


def pick_examples(vs, prim, ncor):
    """Three queries for Section 7, by a fixed rule: the first query (in query order) whose first suggestion is exactly
    the correct set with at least three sightings in at least two cameras; the first whose first suggestion is
    majority-correct but contains a wrong sighting (precision < 1); the first without a correct sighting in another
    camera."""
    f, p, n, c = vs["first_f1"], vs["first_p"], vs["first_n"], vs["first_cams"]
    a = next(q for q in range(len(f)) if prim[q] and f[q] == 1 and n[q] >= 3 and c[q] >= 2)
    b = next(q for q in range(len(f)) if prim[q] and vs["first_maj"][q] == 1 and p[q] < 1)
    z = next(q for q in range(len(f)) if not prim[q])
    return [a, b, z]


if __name__ == "__main__":
    main()
