"""The tables of README.md, generated from the result files (results/comparison.json, latency.json, threshold.json,
builds.json and, once S05 is evaluated, s05.json). CPU only.

  uv run python report_tables.py            # print every table (Markdown)
  uv run python report_tables.py --check    # exit 1 unless every table appears verbatim in README.md

Differences are paired differences to cosine (evaluate.py); * marks a difference whose 95 % interval excludes zero.
mAP, AUROC and differences are rounded to three decimals.
"""
import argparse
import os
import sys

import common
import matching

C = common.load_json("comparison.json")
L = common.load_json("latency.json")
T = common.load_json("threshold.json")
B = common.load_json("builds.json")
S5 = common.load_json("s05.json")
OC = common.load_json("own_camera_removed.json")
S5D = common.load_json("s05_diagnostics.json")
IC = common.load_json("index_check_S02.json")
DT = common.load_json("demo_threshold.json")
M = C["methods"]
CHOSEN = C["outcome"]["chosen"]
ORDER = list(matching.SIMPLICITY)


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def pct(x):
    return f"{100 * x:.1f} %".replace("-", "−")


def iv(v):
    return f"{v[0]:.3f}–{v[1]:.3f}".replace("-", "−") if v[0] >= 0 else f"{v[0]:.3f} to {v[1]:.3f}".replace("-", "−")


def d3(d):
    return f"{d['diff']:+.3f}".replace("-", "−") + ("*" if d["significant"] else "")


def dci(d):
    return f"{d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}".replace("-", "−")


def n0(x):
    return f"{x:,}"


def table(head, rows, align):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def params(p):
    return ", ".join(f"{k} = {v:g}" if isinstance(v, (int, float)) else f"{k} = {v}" for k, v in p.items()) or "—"


def lab(m, bold=False):
    s = matching.LABEL[m] + (" (baseline)" if m == "cosine" else "")
    return f"**{s}**" if bold and m == CHOSEN else s


def latency_of(m, p):
    return next(s for s in L["methods"][m]["settings"] if s["params"] == p)


def tables():
    t = {}
    cos_ms = latency_of("cosine", {})["cpu_ms_median"]
    # Section 1 / 3: cross-validated comparison
    rows = []
    for m in ORDER:
        o = M[m]["cv"]
        v = o["vs_cosine"]
        rows.append([lab(m, True), f3(o["mAP"]), iv(o["mAP_ci"]), "—" if m == "cosine" else d3(v["mAP"]), "—" if m == "cosine" else dci(v["mAP"]),
                     f3(o["A"]), "—" if m == "cosine" else d3(v["A"]), f3(o["R1"]), "—" if m == "cosine" else d3(v["R1"]), f3(o["R5"]),
                     f3(o["auroc"]), "—" if m == "cosine" else d3(v["auroc"]), "—" if m == "cosine" else dci(v["auroc"])])
    t["comparison"] = table(["Method", "mAP", "95 % interval", "− cosine", "95 % interval", "Metric A", "− cosine", "Rank-1", "− cosine",
                             "Recall@5", "AUROC", "− cosine", "95 % interval"], rows,
                            ["---", "---:", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"])
    # the rule
    rows = []
    for m in ORDER[1:]:
        r = M[m]["rule"]
        v = M[m]["cv"]["vs_cosine"]
        yes = lambda b: "yes" if b else "**no**"  # noqa: E731
        rows.append([lab(m), f"{d3(v['mAP'])} ({dci(v['mAP'])})", yes(r["a"]), f"{d3(v['R1'])} ({dci(v['R1'])})", yes(r["b"]),
                     f"{d3(v['auroc'])} ({dci(v['auroc'])})", yes(r["c"]), f"{r['added_cpu_ms']:.2f}".replace("-", "−"), yes(r["d"]),
                     "yes" if r["passes"] else "no"])
    t["rule"] = table(["Method", "(a) mAP − cosine (interval)", "(a)", "(b) Rank-1 − cosine (interval)", "(b)", "(c) AUROC − cosine (interval)", "(c)",
                       "(d) added ms per query", "(d)", "Passes"], rows, ["---", "---", "---", "---", "---", "---", "---", "---:", "---", "---"])
    t["tie"] = tie_table()
    # full-S02 optimum and parameters per fold
    rows = []
    for m in ORDER:
        o = M[m]["full"]
        v = o["vs_cosine"]
        folds = [params(p) for p in M[m]["cv"]["params_per_fold"]]
        same = len(set(folds)) == 1
        rows.append([lab(m), params(o["params"]), f3(o["mAP"]), "—" if m == "cosine" else d3(v["mAP"]), f3(o["A"]), f3(o["R1"]),
                     "—" if m == "cosine" else d3(v["R1"]), f3(o["auroc"]), "—" if m == "cosine" else d3(v["auroc"]),
                     "—" if not M[m]["tuned"] else ("all folds" if same and folds[0] == params(o["params"]) else "; ".join(folds)),
                     len(M[m]["grid"])])
    t["full"] = table(["Method", "Full-S02 optimum", "mAP", "− cosine", "Metric A", "Rank-1", "− cosine", "AUROC", "− cosine",
                       "Setting chosen in each cross-validation fold", "Grid size"], rows,
                      ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---:"])
    # supplementary
    rows = []
    for m in matching.QUERY_SIDE:
        for key, name in ((m, "primary protocol"), (f"{m}/own_camera_excluded_from_query_neighbours", "own camera excluded from the query's neighbours")):
            o = M[m]["cv"] if key == m else C["supplementary"][key]["cv"]
            v = o["vs_cosine"]
            rows.append([lab(m), name, "cross-validated", f3(o["mAP"]), d3(v["mAP"]), dci(v["mAP"]), f3(o["R1"]), d3(v["R1"]), f3(o["auroc"]), d3(v["auroc"])])
    p = C["supplementary"]["k_reciprocal_exact"]["params"]
    for key, name in (("k_reciprocal_exact", "primary protocol"), ("k_reciprocal_exact/own_camera_excluded_from_query_neighbours",
                                                                   "own camera excluded from the query's neighbours")):
        o = C["supplementary"][key]
        v = o["vs_cosine"]
        rows.append(["k-reciprocal re-ranking, batch form for one query", name, params(p), f3(o["mAP"]), d3(v["mAP"]), dci(v["mAP"]), f3(o["R1"]),
                     d3(v["R1"]), f3(o["auroc"]), d3(v["auroc"])])
    t["supplementary"] = table(["Method", "Query neighbour search", "Parameters", "mAP", "− cosine", "95 % interval", "Rank-1", "− cosine", "AUROC",
                                "− cosine"], rows, ["---", "---", "---", "---:", "---:", "---", "---:", "---:", "---:", "---:"])
    # Section 4: latency
    rows = []
    for m in ORDER:
        s = L["methods"][m]["settings"]
        dep = latency_of(m, M[m]["full"]["params"])
        rows.append([lab(m), f"{dep['cpu_ms_median']:.2f}", f"{dep['cpu_ms_p90']:.2f}", f"{dep['cpu_ms_median'] - cos_ms:+.2f}".replace("-", "−"),
                     f"{min(x['cpu_ms_median'] for x in s):.2f}–{max(x['cpu_ms_median'] for x in s):.2f}",
                     f"{dep['prepare_cpu_s']:.2f}", f"{max(x['prepare_cpu_s'] for x in s):.2f}"])
    t["latency"] = table(["Method", "CPU ms per query (full-S02 optimum)", "90th percentile", "Added to cosine", "Range over the grid (median)",
                          "Offline part (s)", "Offline part, largest over the grid (s)"], rows,
                         ["---", "---:", "---:", "---:", "---:", "---:", "---:"])
    if OC:
        t.update(own_camera_tables())
    if T:
        t.update(threshold_tables())
    if B:
        t.update(build_tables())
    if S5:
        t.update(s05_tables())
    if S5D:
        t.update(s05_diagnostic_tables())
    if DT:
        rows = []
        for r in DT["rows"]:
            a, b = r["registered_threshold"], r["demo_threshold"]
            rows.append([r["scenario"], "registered protocol" if r["setting"] == "registered" else "own camera removed from the gallery",
                         f"{pct(a['found'])} / {pct(a['false_found'])} / {a['balanced_accuracy']:.3f}",
                         f"{pct(b['found'])} / {pct(b['false_found'])} / {b['balanced_accuracy']:.3f}", f"{r['present']:,}"])
        t["demo_threshold"] = table(["Scenario", "Setting", f"At {DT['registered_threshold']:.2f} (pre-registered): found / false-found / balanced accuracy",
                                     f"At {DT['demo_threshold']:.2f} (demo index): found / false-found / balanced accuracy", "Present (= absent) queries"],
                                    rows, ["---", "---", "---:", "---:", "---:"])
    if IC:
        t["index_check"] = table(["Check on the rebuilt S02 index (`check_index.py`)", "Result"], [
            ["Largest difference between the scores of `search.score()` and of `matching.py`", f"{IC['score_max_abs_difference_demo_vs_experiment']:.1e}"],
            ["Queries with the same AP as in the comparison", f"{IC['per_query_ap_identical']} of {IC['queries']}"],
            ["Primary mAP through the demo's scoring / in the comparison", f"{IC['mAP_demo']:.5f} / {IC['mAP_experiment']:.5f}"],
            [f"Queries with the same found / not-found decision at {IC['threshold']:.2f}", f"{IC['found_at_threshold_identical']} of {IC['queries']}"],
            ["`search_embedding()` with the manifest's threshold reports found exactly when the decision score reaches it",
             "yes" if IC["found_api_equals_decision_score"] else "no"]], ["---", "---:"])
    return t


def tie_table():
    """Step 2 of the rule: the passing methods against the one with the highest cross-validated mAP (paired, per query)."""
    import numpy as np

    import evaluate

    pq = common.load_json("per_query.json")
    d = evaluate.load_s02()
    vpos = {int(v): i for i, v in enumerate(d["vehicles"])}
    W = evaluate.bootstrap_counts(len(d["vehicles"]))[:, [vpos[int(g)] for g in d["qgid"]]]
    top, rows = C["outcome"].get("highest_cv_mAP"), []
    for m in C["outcome"]["passing"]:
        x = evaluate.diff(np.array(pq["methods"][m]["cv"]["ap"]), np.array(pq["methods"][top]["cv"]["ap"]), W)
        rows.append([lab(m, True), f3(M[m]["cv"]["mAP"]), "—" if m == top else d3(x), "—" if m == top else dci(x),
                     "yes" if m in C["outcome"]["tied_with_highest"] else "no", "yes" if M[m]["query_time_cost"] else "no",
                     ORDER.index(m), "**chosen**" if m == CHOSEN else ""])
    return table(["Method passing (a)–(d)", "Cross-validated mAP", "− highest", "95 % interval", "Tied with the highest", "Query-time cost",
                  "Simplicity rank (1 = simplest after cosine)", "Rule"], rows, ["---", "---:", "---:", "---", "---", "---", "---:", "---"])


def own_camera_tables():
    t = {}
    rows = []
    for m in ORDER[1:]:
        a, b = M[m]["cv"], OC["methods"][m]["cv"]
        rows.append([lab(m), d3(a["vs_cosine"]["mAP"]), d3(b["vs_cosine"]["mAP"]), dci(b["vs_cosine"]["mAP"]), d3(b["vs_cosine"]["R1"]),
                     f3(a["auroc"]), f3(b["auroc"]), d3(b["vs_cosine"]["auroc"]), dci(b["vs_cosine"]["auroc"])])
    t["own_camera"] = table(["Method", "mAP − cosine, primary protocol", "mAP − cosine, own camera removed", "95 % interval",
                             "Rank-1 − cosine, own camera removed", "AUROC, primary protocol", "AUROC, own camera removed", "− cosine",
                             "95 % interval"], rows, ["---", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---"])
    th = OC["threshold"]
    rows = []
    for name, m, x in (("Primary protocol (registered)", CHOSEN, dict(threshold=T["threshold"], threshold_ci=T["threshold_ci"],
                                                                     balanced_accuracy_max=T["balanced_accuracy_max"], auroc=T["auroc"],
                                                                     present_median=T["distributions"]["present_median"],
                                                                     absent_median=T["distributions"]["absent_median"],
                                                                     at_selected_threshold=T["at_threshold"])),
                       ("Own camera removed", CHOSEN, th[CHOSEN]), ("Primary protocol and own camera removed (identical)", "cosine", th["cosine"])):
        z = x["at_selected_threshold"]
        rows.append([name, lab(m), f"{x['threshold']:.2f}", f"{x['threshold_ci'][0]:.3f}–{x['threshold_ci'][1]:.3f}", f"{x['balanced_accuracy_max']:.3f}",
                     f3(x["auroc"]), f"{x['present_median']:.3f} / {x['absent_median']:.3f}",
                     f"{pct(z['found'])} / {pct(z['false_found'])} / {z['balanced_accuracy']:.3f}"])
    t["own_camera_threshold"] = table(["Setting", "Method", "Threshold of the S02 rule", "95 % interval", "Balanced accuracy at it", "AUROC",
                                       "Median decision score, present / absent",
                                       f"At the frozen threshold {T['threshold']:.2f}: found / false-found / balanced accuracy"], rows,
                                      ["---", "---", "---:", "---", "---:", "---:", "---:", "---:"])
    return t


def threshold_tables():
    t = {}
    at = T["at_threshold"]
    rows = [["Threshold (rule: maximal balanced accuracy, rounded)", f"**{T['threshold']:.2f}**"],
            ["Unrounded optimum; 95 % interval over vehicle resamples", f"{T['threshold_unrounded']:.4f}; {T['threshold_ci'][0]:.3f}–{T['threshold_ci'][1]:.3f}"],
            ["Balanced accuracy at the threshold (maximum before rounding)", f"{at['balanced_accuracy']:.3f} ({T['balanced_accuracy_max']:.3f})"],
            ["Found rate, present queries", f"{pct(at['found'])} ({round(at['found'] * T['present'])} of {T['present']})"],
            ["False-found rate, absent queries (leave-vehicle-out)", f"{pct(at['false_found'])} ({round(at['false_found'] * T['absent'])} of {T['absent']})"],
            ["Present queries whose top result is correct and at or above the threshold", pct(at["top_correct_and_above"])],
            ["Precision / recall of the result lists of present queries", f"{pct(at['precision'])} / {pct(at['recall'])}"],
            ["Sightings at or above the threshold per present query", f"{at['returned_per_present_query']:.2f}"],
            ["Missing queries found (no correct sighting in another camera)",
             f"{round(at['missing_found'] * T['missing'])} of {T['missing']}" if T["missing"] else "—"],
            ["AUROC, present against absent (95 % interval)", f"{T['auroc']:.3f} ({T['auroc_ci'][0]:.3f}–{T['auroc_ci'][1]:.3f})"],
            ["Median decision score, present / absent", f"{T['distributions']['present_median']:.3f} / {T['distributions']['absent_median']:.3f}"]]
    t["threshold"] = table(["Quantity (S02)", "Value"], rows, ["---", "---:"])
    rows = []
    grid = sorted(T["table"] + [dict(T["at_threshold"], chosen=True)], key=lambda x: x["threshold"])
    for x in grid + [dict(o, op=k) for k, o in T["operating_points"].items()]:
        name = f"{x['threshold']:.2f}" if "op" not in x else f"{x['threshold']:.3f} (false-found ≤ {float(x['op']):.0%})".replace("%", " %")
        if x.get("chosen"):
            name = f"**{name} (chosen)**"
        rows.append([name, pct(x["found"]), pct(x["false_found"]), f"{x['balanced_accuracy']:.3f}", pct(x["top_correct_and_above"]),
                     pct(x["precision"]) if x["precision"] is not None else "—", pct(x["recall"]), f"{x['returned_per_present_query']:.2f}"])
    t["threshold_grid"] = table(["Threshold", "Found (present)", "False-found (absent)", "Balanced accuracy", "Top result correct and above",
                                 "Precision", "Recall", "Sightings above per present query"], rows,
                                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    return t


def build_tables():
    t = {}
    rows = []
    for k, name in (("S05", "S05, YOLO26x + NMS 0.40 + BoT-SORT, fine-tuned embedder"),):
        if k not in B:
            continue
        c = B[k]["counts"]
        rows.append([name, n0(c["tracks"]), n0(c["tracklets"]), n0(c["sightings"]), n0(c["gt_labelled_sightings"]),
                     f"{n0(c['gt_tracklets_covered'])} of {n0(c['gt_tracklets'])} ({c['gt_tracklets_covered'] / c['gt_tracklets']:.1%})".replace("%", " %"),
                     f"{c['gt_vehicles_with_a_sighting']} of {c['gt_vehicles']}"])
    t["s05_index"] = table(["Index", "Raw tracks", "Tracklets", "Sightings", "Sightings with a GT label", "GT tracklets covered",
                            "GT vehicles with a labelled sighting"], rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:"])
    rows = []
    names = {"S05": "S05, first build", "S05_selected": "S05, rebuilt with the selection", "S02_selected": "S02, rebuilt with the selection",
             "S05_demo": "S05, rebuilt with the demo threshold 0.74 (Section 7.5)"}
    for k in [x for x in names if x in B]:
        s = B[k]["stages"]
        cell = lambda n: "cached" if s[n]["cameras_computed"] == 0 else f"{s[n]['seconds']:.1f}"  # noqa: E731
        rows.append([names[k], cell("detections"), cell("tracks"), cell("tracklets"), cell("crops"), cell("embeddings"),
                     f"{s['index']['seconds']:.1f}", f"{B[k]['total_seconds']:.1f}"])
    t["builds"] = table(["Build", "Detection", "Tracking", "Tracklet filter", "Crops", "Embedding", "Index", "Total"], rows,
                        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    return t


def s05_tables():
    t = {}
    ps, z = S5["photo_search"], S5["at_frozen_threshold"]
    c2, t2 = M[CHOSEN], T["at_threshold"]
    rows = [["Primary photo-search mAP", f"{f3(c2['full']['mAP'])} ({iv(c2['full']['mAP_ci'])})", f"{f3(ps['mAP'])} ({iv(ps['mAP_ci'])})"],
            ["Metric A", f"{f3(c2['full']['A'])} ({iv(c2['full']['A_ci'])})", f"{f3(ps['A'])} ({iv(ps['A_ci'])})"],
            ["Rank-1", f"{f3(c2['full']['R1'])} ({iv(c2['full']['R1_ci'])})", f"{f3(ps['R1'])} ({iv(ps['R1_ci'])})"],
            ["Recall@5", f"{f3(c2['full']['R5'])} ({iv(c2['full']['R5_ci'])})", f"{f3(ps['R5'])} ({iv(ps['R5_ci'])})"],
            ["AUROC, present against absent", f"{f3(T['auroc'])} ({iv(T['auroc_ci'])})", f"{f3(ps['auroc'])} ({iv(ps['auroc_ci'])})"],
            [f"Found rate at {S5['selection']['threshold']:.2f} (present)", pct(t2["found"]),
             f"{pct(z['found'])} ({pct(z['found_ci'][0])}–{pct(z['found_ci'][1])})"],
            [f"False-found rate at {S5['selection']['threshold']:.2f} (absent)", pct(t2["false_found"]),
             f"{pct(z['false_found'])} ({pct(z['false_found_ci'][0])}–{pct(z['false_found_ci'][1])})"],
            ["Balanced accuracy at the threshold", f"{t2['balanced_accuracy']:.3f}", f"{z['balanced_accuracy']:.3f}"],
            ["Top result correct and at or above the threshold", pct(t2["top_correct_and_above"]), pct(z["top_correct_and_above"])],
            ["Precision / recall of the result lists above the threshold", f"{pct(t2['precision'])} / {pct(t2['recall'])}",
             f"{pct(z['precision'])} / {pct(z['recall'])}"],
            ["Queries: total / present / missing", f"{C['queries']} / {C['present_queries']} / {C['missing_queries']}",
             f"{n0(S5['queries'])} / {n0(S5['present_queries'])} / {S5['missing_queries']}"],
            ["Missing queries found at the threshold", f"{round(t2['missing_found'] * T['missing'])} of {T['missing']}",
             f"{round(z['missing_found'] * S5['missing_queries'])} of {S5['missing_queries']}"],
            ["Median decision score, present / absent", f"{T['distributions']['present_median']:.3f} / {T['distributions']['absent_median']:.3f}",
             f"{S5['distributions']['present_median']:.3f} / {S5['distributions']['absent_median']:.3f}"],
            ["Threshold of the S02 rule applied to S05 (diagnostic, not used)", f"{T['threshold']:.2f}",
             f"{S5['diagnostic_s05_optimum_not_used']['threshold']:.2f} (balanced accuracy {S5['diagnostic_s05_optimum_not_used']['balanced_accuracy']:.3f})"]]
    t["s05"] = table(["Quantity", "S02 (selection)", "S05 (held out, evaluated once)"], rows, ["---", "---:", "---:"])
    return t


def s05_diagnostic_tables():
    fz, co, oc = S5["photo_search"], S5D["cosine"], S5D["own_camera_removed"]
    dfz, doc = S5D["cosine"]["frozen_minus_cosine"], oc["minus_cosine"]
    rows = []
    for k, name in (("mAP", "Primary photo-search mAP"), ("A", "Metric A"), ("R1", "Rank-1"), ("R5", "Recall@5"), ("auroc", "AUROC, present against absent")):
        rows.append([name, f3(fz[k]), f3(co[k]), d3(dfz[k]), dci(dfz[k]), f3(oc[k]), d3(doc[k]), dci(doc[k])])
    z, zc, zo = S5["at_frozen_threshold"], co["at_frozen_threshold"], oc["at_frozen_threshold"]
    t = S5["selection"]["threshold"]
    rows.append([f"Found / false-found at {t:.2f}", f"{pct(z['found'])} / {pct(z['false_found'])}", f"{pct(zc['found'])} / {pct(zc['false_found'])}", "", "",
                 f"{pct(zo['found'])} / {pct(zo['false_found'])}", "", ""])
    rows.append([f"Balanced accuracy at {t:.2f}", f"{z['balanced_accuracy']:.3f}", f"{zc['balanced_accuracy']:.3f}", "", "", f"{zo['balanced_accuracy']:.3f}", "", ""])
    rows.append(["Threshold of the S02 rule applied to S05 (balanced accuracy)",
                 f"{S5['diagnostic_s05_optimum_not_used']['threshold']:.2f} ({S5['diagnostic_s05_optimum_not_used']['balanced_accuracy']:.3f})",
                 f"{co['s05_optimum_threshold']:.2f} ({co['s05_optimum_balanced_accuracy']:.3f})", "", "",
                 f"{oc['optimum_threshold']:.2f} ({oc['optimum_balanced_accuracy']:.3f})", "", ""])
    return {"s05_diagnostics": table(["Quantity (S05)", "Cross-camera DBA (frozen, registered protocol)", "Cosine (diagnostic)", "Frozen − cosine", "95 % interval",
                                      "Cross-camera DBA, own camera removed (diagnostic)", "− cosine", "95 % interval"], rows,
                                     ["---", "---:", "---:", "---:", "---", "---:", "---:", "---"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--check", action="store_true", help="check that every table appears verbatim in README.md")
    args = ap.parse_args()
    t = tables()
    if not args.check:
        for k, v in t.items():
            print(f"<!-- {k} -->\n{v}\n")
        return
    readme = open(os.path.join(common.EXP, "README.md")).read()
    missing = [k for k, v in t.items() if v not in readme]
    print(f"{len(t) - len(missing)} of {len(t)} tables appear verbatim in README.md" + (f"; missing: {', '.join(missing)}" if missing else ""))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
