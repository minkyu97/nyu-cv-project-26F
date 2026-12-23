"""The tables of README.md, generated from the result files. CPU only.

  uv run python report_tables.py            # print every table (Markdown)
  uv run python report_tables.py --check    # exit 1 unless every table appears verbatim in README.md

Shares are percentages with one decimal; intervals are 95 % (bootstrap over the S05 vehicles for Part 1, Wilson for the
labelled sample); metric values are rounded to three decimals.
"""
import argparse
import os
import sys

import common
import labels

DEC = common.load_json("decomposition.json")
COV = common.load_json("coverage.json")
ATT = common.load_json("attributes.json")
REF = common.load_json("reference.json")
LAB = common.load_json("labels_summary_human.json")  # the main result: the sheet of the cross-check
LAB_AI = common.load_json("labels_summary.json")  # the sample labels assigned by an AI model
AGR = common.load_json("agreement.json")
SAM = common.load_json("sample.json")
SETTINGS = (("registered", "Registered protocol"), ("own_camera_removed", "Own camera removed"))
TS = ("0.74", "0.78")
KIND_NAMES = {"correct": "correct", "wrong": "another GT vehicle", "unlabelled_query_vehicle": "unlabelled, overlaps the query's vehicle",
              "unlabelled_other_vehicle": "unlabelled, overlaps another GT vehicle", "unlabelled_no_gt": "unlabelled, no GT overlap"}


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def d3(d):
    return f"{d['diff']:+.3f}".replace("-", "−") + ("*" if d["significant"] else "")


def dci(d):
    return f"{d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}".replace("-", "−")


def pct(x):
    return f"{100 * x:.1f} %"


def pci(ci):
    return f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f} %"


def sh(s):
    """n (share, interval) of a share_ci / Wilson record."""
    return f"{s['n']:,} ({pct(s['share'])}; {pci(s['ci'])})" if s["ci"] else f"{s['n']:,}"


def n0(x):
    return f"{x:,}"


def table(head, rows, align):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def n_sightings():
    return len(common.load_json("per_query.json")["sighting_ids"])


def t_checks():
    c = DEC["check_against_matching_threshold"]
    q = REF["query_check"]
    n_q = DEC["registered"]["queries"]
    same = ("not compared (no earlier embeddings)" if q["identical"] is None else
            f"{q['queries']:,} of {n_q:,}" if all(q["identical"].values()) else "no")
    rows = [("Query crops and embeddings re-created by `reference.py` and identical to those of the S05 evaluation", same),
            ("Largest difference of the best score per query to `experiments/matching_threshold` (its values are rounded to 6 decimals)",
             f"{c['best_score_max_abs_difference']:.1e}"),
            ("AP (primary and metric A) and Rank-1 of every query equal to those of `experiments/matching_threshold`",
             "yes" if c["ap_identical"] and c["A_identical"] and c["r1_identical"] else "no"),
            ("Largest difference of the leave-vehicle-out score per query", f"{c['absent_max_abs_difference']:.1e}"),
            (f"GT labels of all {n_sightings():,} sightings reproduced by the label rule from the cached tracklets; tracklets reproduced by the filter from the cached raw tracks",
             "yes" if COV.get("index_labels_and_tracklets_reproduced") else "no")]
    return table(["Check", "Result"], rows, ["---", "---:"])


def t_returned():
    rows = []
    for s, name in SETTINGS:
        for t in TS:
            r = DEC[s][t]["returned_present"]
            T = r["totals"]
            unl = T["unlabelled_query_vehicle"] + T["unlabelled_other_vehicle"] + T["unlabelled_no_gt"]
            rows.append((name, t, n0(r["returned"]), n0(T["correct"]), n0(T["wrong"]), n0(unl),
                         f"{n0(T['unlabelled_query_vehicle'])} / {n0(T['unlabelled_other_vehicle'])} / {n0(T['unlabelled_no_gt'])}",
                         pct(r["precision"]), pct(r["precision_labelled"]), pct(r["recall"]),
                         f"{r['per_query_returned_mean']:.2f} / {r['per_query_returned_median']:.0f}",
                         sh(r["queries_with_wrong"]), sh(r["queries_with_unlabelled"])))
    return table(["Setting", "Threshold", "Returned", "Correct", "Another GT vehicle", "Unlabelled",
                  "Unlabelled: overlaps the query's vehicle / another vehicle / no GT", "Precision", "Precision among labelled",
                  "Recall", "Returned per query: mean / median", "Queries with a sighting of another GT vehicle",
                  "Queries with an unlabelled sighting"], rows, ["---", "---:"] + ["---:"] * 11)


def t_absent():
    rows = []
    for s, name in SETTINGS:
        for t in TS:
            a = DEC[s][t]["absent"]
            f = a["false_found_first"]
            m = DEC[s][t]["returned_missing"]
            rows.append((name, t, sh(a["false_found"]), n0(f["wrong"]["n"]), n0(f["unlabelled_query_vehicle"]["n"]),
                         n0(f["unlabelled_other_vehicle"]["n"]), n0(f["unlabelled_no_gt"]["n"]),
                         f"{m['found']} of {m['queries']}"))
    return table(["Setting", "Threshold", "Absent queries found falsely", "First result: another GT vehicle",
                  "Unlabelled, overlaps the removed vehicle", "Unlabelled, overlaps another vehicle", "Unlabelled, no GT overlap",
                  "Missing queries found"], rows, ["---", "---:"] + ["---:"] * 6)


def t_stage():
    names = dict(coverage="Coverage: no correct sighting in another camera", rank_2_5="Ranking: first correct at rank 2–5",
                 rank_below_5="Ranking: first correct below rank 5", threshold='Threshold: first result correct but below it ("Not found")',
                 correct="Correct first result at or above the threshold")
    cols = [(s, t) for s, _ in SETTINGS for t in TS]
    rows = [(names[k],) + tuple(sh(DEC[s][t]["stage"][k]) for s, t in cols) for k in names]
    head = ["Stage that fails first"] + [f"{dict(SETTINGS)[s]}, {t}" for s, t in cols]
    return table(head, rows, ["---"] + ["---:"] * len(cols))


def t_first_result():
    rows = []
    for k in ("wrong", "unlabelled_query_vehicle", "unlabelled_other_vehicle", "unlabelled_no_gt"):
        r = [KIND_NAMES[k]]
        for s, _ in SETTINGS:
            for t in TS:
                x = DEC[s][t]["ranking_first_result"][k]
                r.append(f"{x['at_or_above']} / {x['below']}")
        rows.append(r)
    tot = ["all"]
    for s, _ in SETTINGS:
        for t in TS:
            x = DEC[s][t]["ranking_first_result"]
            tot.append(f"{sum(v['at_or_above'] for v in x.values())} / {sum(v['below'] for v in x.values())}")
    rows.append(tot)
    head = ["First result of a ranking failure"] + [f"{dict(SETTINGS)[s]}, {t}: at or above / below" for s, _ in SETTINGS for t in TS]
    return table(head, rows, ["---"] + ["---:"] * 4)


def t_user():
    rows = []
    for s, name in SETTINGS:
        for t in TS:
            u = DEC[s][t]["user_present"]
            rows.append((name, t, sh(u["correct_first"]), sh(u["wrong_first"]), sh(u["not_found"]), sh(DEC[s][t]["absent"]["false_found"])))
    return table(["Setting", "Threshold", "Present: correct first result", "Present: wrong first result", 'Present: "Not found"',
                  "Absent: found falsely"], rows, ["---", "---:", "---:", "---:", "---:", "---:"])


def t_coverage():
    names = dict(not_detected="Not detected", detected_not_tracked="Detected, not tracked", merged="Merged with another vehicle",
                 fragmented="Fragmented (label rule not met)", filtered="Removed by the tracklet filter", label_lost="Label lost after the filter")
    refined = dict(not_detected="fewer than 3 GT boxes in total: {too_few_gt_boxes}; other: {not_detected}",
                   fragmented=("one raw track matched to ≥ 90 % of the GT boxes: {label_rule_whole}; to fewer: {label_rule_partial}; "
                               "the track's majority is another vehicle: {label_rule_other_majority}"),
                   filtered="{filtered}")
    rules = dict(too_short="too short", roi_share="outside the ROI", static="too little movement")
    vals = dict(COV["refined"], filtered="; ".join(f"{' and '.join(rules[x] for x in k.split('+'))}: {v}" for k, v in COV["filter_failures"].items()))
    for k in ("too_few_gt_boxes", "not_detected", "label_rule_whole", "label_rule_partial", "label_rule_other_majority"):
        vals.setdefault(k, 0)
    rows = []
    for k, name in names.items():
        c = COV["causes"][k]
        rows.append((name, n0(c["n"]), pct(c["share"]), "—" if c["frames_median"] is None else f"{c['frames_median']:.0f}",
                     n0(c["shorter_than_10_frames"]), refined.get(k, "").format(**vals) or "—"))
    rows.append(("All uncovered GT tracklets", n0(COV["uncovered"]), "100.0 %", "", n0(COV["uncovered_shorter_than_10_frames"]), ""))
    return table(["Cause (first stage that loses the GT tracklet)", "GT tracklets", "Share", "Median GT boxes", "Shorter than 10 frames",
                  "Split (added after the first results)"], rows, ["---", "---:", "---:", "---:", "---:", "---"])


def t_missing():
    rows = []
    for m in COV["missing_queries"]:
        for g in m["other_gt_tracklets"]:
            why = g["cause"] + (f" ({', '.join(g['filter_failures'])})" if g.get("filter_failures") else "")
            rows.append((m["query"], g["camera"], g["frames"], g["frames_with_detection"], why))
    return table(["Missing query (camera / vehicle)", "Camera of its other GT tracklet", "GT boxes", "GT boxes matched by a detection",
                  "Cause"], rows, ["---", "---", "---:", "---:", "---"])


def t_decomposition():
    M = DEC["map_decomposition"]
    names = (("registered", "Cross-camera DBA, registered protocol"), ("own_camera_removed", "Cross-camera DBA, own camera removed"),
             ("cosine", "Cosine similarity"))
    rows = []
    for k, name in names:
        m = M[k]
        rows.append((name, f3(m["index_A"]["mean"]), f3(m["restricted_reference_A"]["mean"]), f3(m["reference_A"]["mean"]),
                     d3(m["total"]), dci(m["total"]), d3(m["ranking_loss"]), dci(m["ranking_loss"]), d3(m["coverage_loss"]),
                     dci(m["coverage_loss"]), f"{f3(m['index_mAP']['mean'])} / {f3(m['reference_mAP']['mean'])}",
                     f"{f3(m['index_R1']['mean'])} / {f3(m['reference_R1']['mean'])}"))
    R = DEC["relaxed_labels_diagnostic"]
    rows.append(("Cross-camera DBA, registered protocol, relaxed GT labels (diagnostic)", f3(R["A"]["mean"]),
                 f3(R["restricted_reference_A"]["mean"]), f3(M["registered"]["reference_A"]["mean"]), d3(R["total"]), dci(R["total"]),
                 d3(R["ranking_loss"]), dci(R["ranking_loss"]), d3(R["coverage_loss"]), dci(R["coverage_loss"]),
                 f"{f3(R['mAP']['mean'])} / {f3(M['registered']['reference_mAP']['mean'])}",
                 f"{f3(R['R1']['mean'])} / {f3(M['registered']['reference_R1']['mean'])}"))
    return table(["Scores", "Metric A, index", "Restricted reference", "Reference (ceiling)", "Total gap", "95 % interval", "Ranking loss",
                  "95 % interval", "Coverage loss", "95 % interval", "Primary mAP: index / reference", "Rank-1: index / reference"],
                 rows, ["---"] + ["---:"] * 3 + ["---:", "---"] * 3 + ["---:", "---:"])


def t_relaxed():
    R = DEC["relaxed_labels_diagnostic"]
    M = DEC["map_decomposition"]["registered"]
    reg = DEC["registered"]["ranking"]
    labelled = n_sightings() - DEC["unlabelled_sightings"]["sightings"]
    rows = [("Sightings with a GT label", n0(labelled), n0(labelled + R["relabelled_sightings"])),
            ("GT tracklets covered", n0(COV["covered"]), n0(R["gt_tracklets_covered"])),
            ("Queries without a correct sighting in another camera", n0(DEC["registered"]["missing"]), n0(R["missing_queries"])),
            ("Top-1 errors", n0(reg["top1_errors"]), n0(R["top1_errors"])),
            ("Rank-1", f3(reg["rank1"]["mean"]), f"{f3(R['R1']['mean'])} ({d3(R['R1_minus_gt_labels'])}, {dci(R['R1_minus_gt_labels'])})"),
            ("Metric A", f3(M["index_A"]["mean"]), f"{f3(R['A']['mean'])} ({d3(R['A_minus_gt_labels'])}, {dci(R['A_minus_gt_labels'])})"),
            ("Primary photo-search mAP", f3(reg["mAP"]["mean"]), f3(R["mAP"]["mean"]))]
    return table(["Quantity (S05, registered protocol)", "GT labels of the index", "Relaxed GT labels (diagnostic)"], rows, ["---", "---:", "---:"])


ATT_NAMES = (("size_Q", "Longest side of the query box (px)"), ("n_correct", "Correct sightings available"),
             ("occ_Q", "Occlusion of the query box"), ("trunc_Q", "Query box at the frame border"),
             ("size_C", "Size of the best correct sighting C (px)"), ("occ_C", "Occlusion of C"), ("trunc_C", "C at the frame border"),
             ("size_W", "Size of the best non-correct sighting W (px)"), ("occ_W", "Occlusion of W"), ("trunc_W", "W at the frame border"),
             ("W_overlaps_query_vehicle", "W overlaps the query's vehicle (label-rule vote)"),
             ("W_cam_has_correct", "The query's vehicle has a correct sighting in the camera of W"))


def t_attributes():
    rows = []
    for k, name in ATT_NAMES:
        for b in ATT["bins"][k]:
            if not b["queries"]:
                continue
            rows.append((name, b["bin"], n0(b["queries"]), n0(b["errors"]), pct(b["error_rate"]), pci(b["ci"]),
                         pct(b["share_of_errors"]), pct(b["share_of_correct"])))
            name = ""
    return table(["Attribute", "Bin", "Present queries", "Top-1 errors", "Error rate", "95 % interval", "Share of the errors",
                  "Share of the correct results"], rows, ["---", "---", "---:", "---:", "---:", "---", "---:", "---:"])


def t_margin():
    D = ATT["distributions"]
    ne, nc = ATT["top1_errors"], ATT["present"] - ATT["top1_errors"]
    rows = [(b, f"{D['margin_errors'][b]} ({pct(D['margin_errors'][b] / ne)})", f"{D['margin_correct'][b]} ({pct(D['margin_correct'][b] / nc)})")
            for b in D["margin_errors"]]
    rows.append(("median", f3(D["margin_errors_median"]), f3(D["margin_correct_median"])))
    return table(["Score margin", "Top-1 errors: s(W) − s(C)", "Correct Top-1 results: s(C) − s(W)"], rows, ["---", "---:", "---:"])


def t_kind():
    k = ATT["W_kind_of_errors"]
    n = ATT["top1_errors"]
    rows = [(KIND_NAMES[x], n0(k.get(x, 0)), pct(k.get(x, 0) / n)) for x in ("wrong", "unlabelled_query_vehicle", "unlabelled_other_vehicle",
                                                                             "unlabelled_no_gt")]
    return table(["Wrong first sighting of a Top-1 error", "Top-1 errors", "Share"], rows, ["---", "---:", "---:"])


def t_pairs():
    pairs = sorted(ATT["top1_camera_pairs"], key=lambda p: (-p["errors"], p["query"], p["top"]))[:8]
    rows = [(p["query"], p["top"], n0(p["errors"]), n0(p["queries"])) for p in pairs]
    return table(["Query camera", "Camera of the first result", "Top-1 errors", "Queries whose first result lies in that camera"],
                 rows, ["---", "---", "---:", "---:"])


def t_causes():
    rows = []
    names = {c[0]: (c[1], c[2]) for c in labels.CAUSES}
    for k, (name, cond) in names.items():
        s = LAB["primary_cause"][k]
        bl = LAB["by_wrong_label"]
        rows.append((name, n0(s["n"]), pct(s["share"]), pci(s["ci"]), bl["labelled"]["primary_cause"][k], bl["unlabelled"]["primary_cause"][k],
                     LAB["primary_cause_at_or_above_demo_threshold"][k], ", ".join(LAB["representative_cases"][k]) or "—"))
    rows.append(("All", n0(LAB["cases"]), "100.0 %", "", bl["labelled"]["cases"], bl["unlabelled"]["cases"],
                 LAB["first_result_at_or_above_demo_threshold"]["n"], ""))
    return table(["Primary cause", "Cases", "Share", "95 % interval (Wilson)", "B with another GT id", "B unlabelled",
                  "First result at or above 0.74", "Cases in Figure 5"], rows, ["---", "---:", "---:", "---", "---:", "---:", "---:", "---"])


FIELD_ROWS = (("similarity", "Similarity of A and B"), ("gt_doubt", "GT doubt"), ("crop_problem", "Crop problem"),
              ("viewpoint_same", "Query and C show the same side"), ("view_query", "View of the query"),
              ("view_correct", "View of C"), ("view_wrong", "View of B"), ("occlusion_query", "Occlusion of the query"),
              ("occlusion_wrong", "Occlusion of B"), ("occlusion_correct", "Occlusion of C"), ("truncated_query", "Query truncated"),
              ("truncated_wrong", "B truncated"), ("truncated_correct", "C truncated"),
              ("small_blurred_query", "Query too small or blurred"), ("small_blurred_wrong", "B too small or blurred"),
              ("small_blurred_correct", "C too small or blurred"), ("type_a", "Type of A"), ("type_b", "Type of B"),
              ("colour_a", "Colour of A"), ("colour_b", "Colour of B"))


def t_fields():
    F = LAB["fields"]
    rows = []
    for f, name in FIELD_ROWS:
        vals = [f"{v}: {s['n']} ({pct(s['share'])}; {pci(s['ci'])})" for v, s in F[f].items() if s["n"]]
        rows.append((name, "; ".join(vals)))
    return table(["Field", "Value: cases (share; 95 % Wilson interval)"], rows, ["---", "---"])


def resemblance_rows(lab):
    k = lab["gt_doubt_by_automatic_kind"]
    return [("B has the type and colour of A (similarity 1 or 2)", sh(lab["look_alike_any"])),
            ("B looks like the same model (similarity 1)", sh(lab["same_model"])),
            ("The query and C show different sides", sh(lab["view_change_any"])),
            ("At least one of the three crops partly or heavily occluded", sh(lab["any_occlusion"])),
            ("At least one of the three crops heavily occluded", sh(lab["any_heavy_occlusion"])),
            ("At least one crop truncated, too small or blurred", sh(lab["any_poor_crop"])),
            ("GT doubt, B with another GT id", f"{k['wrong']['gt_doubt']} of {k['wrong']['cases']}"),
            ("GT doubt, B unlabelled and overlapping the query's vehicle (automatic)", f"{k['unlabelled_query_vehicle']['gt_doubt']} of {k['unlabelled_query_vehicle']['cases']}"),
            ("GT doubt, B unlabelled and overlapping another vehicle (automatic)", f"{k['unlabelled_other_vehicle']['gt_doubt']} of {k['unlabelled_other_vehicle']['cases']}"),
            ("GT doubt, B unlabelled without GT overlap (automatic)", f"{k['unlabelled_no_gt']['gt_doubt']} of {k['unlabelled_no_gt']['cases']}")]


def t_resemblance():
    return table(["Regardless of the precedence (60 cases)", "Cases"], resemblance_rows(LAB), ["---", "---:"])


def t_label_comparison():
    rows = [(f"Primary cause: {name}", sh(LAB["primary_cause"][k]), sh(LAB_AI["primary_cause"][k])) for k, name, _ in labels.CAUSES]
    rows += [(h[0], h[1], a[1]) for h, a in zip(resemblance_rows(LAB), resemblance_rows(LAB_AI))]
    return table(["Quantity (60 cases)", "Cross-check by a person", "AI labels"], rows, ["---", "---:", "---:"])


def t_agreement():
    rows = []
    for f, name in FIELD_ROWS + (("primary_cause", "Primary cause (derived)"),):
        v = AGR["fields"][f]
        a, k, c = v["agreement_ci"], v["kappa"], v["kappa_ci"]
        rows.append((name, f"{100 * v['agreement']:.0f} %", f"{100 * a[0]:.0f}–{100 * a[1]:.0f} %",
                     "undefined" if k is None else f"{k:.2f}", "—" if c is None else f"{c[0]:.2f} to {c[1]:.2f}"))
    return table(["Field", "Agreement", "95 % interval", "Cohen's kappa", "95 % interval"], rows, ["---", "---:", "---", "---:", "---"])


def t_confusion():
    C = AGR["primary_cause_confusion"]
    names = labels.CAUSE_NAMES
    rows = [(name, *(C[k][h] for h in names), sum(C[k].values())) for k, name, _ in labels.CAUSES]
    rows.append(("All", *(sum(C[a][h] for a in names) for h in names), AGR["cases"]))
    return table(["AI label \\ person"] + [c[1] for c in labels.CAUSES] + ["All"], rows, ["---"] + ["---:"] * (len(names) + 1))


def t_summary():
    r = DEC["registered"]
    o = DEC["own_camera_removed"]
    M = DEC["map_decomposition"]["registered"]
    rows = [("Top-1 errors (registered / own camera removed)", f"{r['ranking']['top1_errors']} / {o['ranking']['top1_errors']} of {r['present']:,} present queries"),
            ("Correct first result at 0.74 (registered / own camera removed)",
             f"{pct(r['0.74']['user_present']['correct_first']['share'])} / {pct(o['0.74']['user_present']['correct_first']['share'])}"),
            ("Returned sightings at 0.74: correct / another GT vehicle / unlabelled",
             "{c:,} / {w:,} / {u:,}".format(c=r["0.74"]["returned_present"]["totals"]["correct"], w=r["0.74"]["returned_present"]["totals"]["wrong"],
                                            u=sum(r["0.74"]["returned_present"]["totals"][k] for k in ("unlabelled_query_vehicle", "unlabelled_other_vehicle", "unlabelled_no_gt")))),
            ("Metric A: index / GT-tracklet ceiling; ranking loss / coverage loss",
             f"{f3(M['index_A']['mean'])} / {f3(M['reference_A']['mean'])}; {d3(M['ranking_loss'])} / {d3(M['coverage_loss'])}"),
            ("Uncovered GT tracklets that the label rule cannot or does not label although a raw track follows the vehicle",
             f"{COV['refined'].get('too_few_gt_boxes', 0) + COV['refined'].get('label_rule_whole', 0)} of {COV['uncovered']}"),
            ("Labelled sample (labels of the cross-check by a person): primary cause viewpoint change / truncated, small or blurred crop / look-alike",
             " / ".join(f"{LAB['primary_cause'][k]['n']} ({pct(LAB['primary_cause'][k]['share'])})" for k in ("viewpoint", "poor_crop", "look_alike")))]
    return table(["Quantity (S05)", "Value"], rows, ["---", "---:"])


def tables():
    return dict(summary=t_summary(), checks=t_checks(), returned=t_returned(), absent=t_absent(), stage=t_stage(), first_result=t_first_result(),
                user=t_user(), coverage=t_coverage(), missing=t_missing(), decomposition=t_decomposition(), relaxed=t_relaxed(),
                attributes=t_attributes(), margin=t_margin(), kind=t_kind(), pairs=t_pairs(), causes=t_causes(), fields=t_fields(),
                resemblance=t_resemblance(), agreement=t_agreement(), confusion=t_confusion(), label_comparison=t_label_comparison())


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
