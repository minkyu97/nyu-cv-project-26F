"""The tables of README.md, generated from results/eval.json and results/builds.json. CPU only.

  uv run python report_tables.py            # print every table (Markdown)
  uv run python report_tables.py --check    # exit 1 unless every table appears verbatim in README.md

Differences are paired differences (evaluate.py); * marks a difference whose 95 % interval excludes zero (the flag
`significant` stored with each difference). mAP and differences are rounded to three decimals.
"""
import argparse
import os
import sys

import common

R = common.load_json("eval.json")
B = common.load_json("builds.json")
P, I, T, L, C, SUP, REF = R["photo_search"], R["index"], R["timing"], R["linking"], R["crop_sensitivity"], R["supplementary"], R["gt_reference"]
BASE, CHOSEN = R["baseline"], R["selection_rule"]["chosen"]
PRIM, SEC = R["primary"], R["secondary"]
by_map = sorted(PRIM, key=lambda n: -P[n]["mAP"])


def lab(n, bold_choice=False):
    s = common.label(common.parse(n)) + (" (baseline)" if n == BASE else "")
    return f"**{s} (rule's choice)**" if bold_choice and n == CHOSEN else s


def f3(x):
    return f"{x:.3f}".replace("-", "−")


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


def dash_or(n, ref, f):
    return "—" if n == ref else f


def tables():
    incomplete = [n for n in PRIM if not T[n]["complete"]]
    if incomplete:
        raise SystemExit(f"build times not measured in full for {', '.join(incomplete)} (timing in results/eval.json); rebuild them "
                         "after deleting the cached stages")
    t = {}
    # Section 1: the 9 primary combinations
    rows = []
    for n in by_map:
        p, i, tm = P[n], I[n], T[n]
        db = p["mAP_diff_vs_baseline"]
        m = f"**{f3(p['mAP'])}**" if n == CHOSEN else f3(p["mAP"])
        rows.append([lab(n, True), m, iv(p["mAP_ci"]), dash_or(n, BASE, d3(db)), dash_or(n, BASE, dci(db)), f3(p["R1"]), f3(p["R5"]),
                     p["queries_without_correct"], i["gt_tracklets_covered"], f"{i['sightings_per_covered_gt_tracklet']:.2f}", i["merged"],
                     i["unlabelled"], f"{tm['total_seconds']:.0f}"])
    t["summary"] = table(["Combination", "Photo-search mAP", "95 % interval", "− baseline", "95 % interval", "Rank-1", "Recall@5",
                          "Queries without a correct sighting", "GT tracklets covered", "Sightings per covered GT tracklet", "Merged sightings",
                          "Unlabelled sightings", "Build time (s)"], rows, ["---", "---:", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:",
                                                                         "---:", "---:", "---:"])
    # the rule under each metric
    rule_rows = [("Primary (pre-registered)", R["selection_rule"])] + [(name, SUP[m]["rule"]) for m, name in
                                                                         (("A", "A (added after the first results)"),
                                                                          ("B", "B (added after the first results)"),
                                                                          ("B_max", "B′, a variant of B (added after the first results)"))]
    rows = [[name, lab(r["best"]), ", ".join(lab(x) for x in r["not_significantly_below_best"]), "yes" if r["baseline_among_them"] else "no",
             r["step_applied"], lab(r["chosen"])] for name, r in rule_rows]
    t["rules"] = table(["Metric", "Best", "Not significantly below the best", "Baseline among them", "Step applied", "Rule's choice"], rows,
                       ["---", "---", "---", "---", "---:", "---"])
    # Section 3
    best = R["selection_rule"]["best"]
    rows = []
    for n in by_map:
        p = P[n]
        d = p["mAP_diff_vs_best"]
        rows.append([lab(n), f3(p["mAP"]), dash_or(n, best, d3(d)), dash_or(n, best, dci(d)), f3(p["R1"]), iv(p["R1_ci"]), f3(p["R5"]),
                     f3(p["mAP_queries_with_correct"])])
    t["photo_search"] = table(["Combination", "mAP", "− best", "95 % interval", "Rank-1", "95 % interval", "Recall@5",
                               "mAP of the queries with a correct sighting"], rows, ["---", "---:", "---:", "---", "---:", "---", "---:", "---:"])
    for m, key in (("A", "metric_A"), ("B", "metric_B"), ("B_max", "metric_B_max")):
        res, bm = SUP[m]["results"], SUP[m]["rule"]["best"]
        rows = []
        for n in sorted(PRIM, key=lambda n: -res[n]["mAP"]):
            x = res[n]
            db, dbest = x["mAP_diff_vs_baseline"], x["mAP_diff_vs_best"]
            row = [lab(n), f3(x["mAP"]), iv(x["mAP_ci"]), dash_or(n, BASE, d3(db)), dash_or(n, BASE, dci(db)), dash_or(n, bm, d3(dbest)),
                   dash_or(n, bm, dci(dbest))]
            if m == "A":
                row += [P[n]["queries_with_an_uncovered_gt_tracklet"], f3(P[n]["mAP"])]
            rows.append(row)
        head = ["Combination", "mAP", "95 % interval", "− baseline", "95 % interval", "− best", "95 % interval"]
        align = ["---", "---:", "---", "---:", "---", "---:", "---"]
        if m == "A":
            head += ["Queries whose vehicle has a GT tracklet without any sighting", "Primary metric"]
            align += ["---:", "---:"]
        t[key] = table(head, rows, align)
    # Section 4
    rows = []
    for n in PRIM:
        i = I[n]
        fps = i["frames_per_sighting_median"]
        rows.append([lab(n), n0(i["raw_tracks"]), i["sightings"], i["labelled"], f"{i['unlabelled']} ({i['unlabelled_share']:.0%})".replace("%", " %"),
                     i["gt_tracklets_covered"], f"{i['sightings_per_covered_gt_tracklet']:.2f}", i["merged"], f"{fps:g}"])
    t["index"] = table(["Combination", "Raw tracks", "Sightings", "Labelled", "Unlabelled (share)", "GT tracklets covered",
                        "Sightings per covered GT tracklet", "Merged", "Frames per sighting (median)"], rows,
                       ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    ks = dict(bytetrack="x, y, aspect, height", fasttrack="x, y, aspect, height", botsort="x, y, width, height", tracktrack="x, y, width, height")
    rows = []
    for n in PRIM:
        g = I[n]["diagnostics"]
        a = g["box_alignment"]
        rows.append([lab(n), ks[common.parse(n)[2]], f"{a['iou_to_detection_median']:.3f}", f"{a['share_iou_to_detection_below_0_8']:.1%}".replace("%", " %"),
                     f"{a['log_aspect_diff_median']:.3f}", f"{a['log_aspect_diff_p90']:.3f}", f"{g['iou_to_own_gt_median']:.3f}"])
    t["diagnostics"] = table(["Combination", "Kalman filter state", "Median IoU with the detection", "Boxes with IoU < 0.8",
                              "Median \\|Δ log aspect ratio\\|", "90th percentile", "Median IoU with the own GT box"], rows,
                             ["---", "---", "---:", "---:", "---:", "---:", "---:"])
    # Section 5
    rows = []
    for n in [BASE] + SEC:
        p, i = P[n], I[n]
        dn, db = p["mAP_diff_vs_nms"], p["mAP_diff_vs_baseline"]
        rows.append([lab(n).replace(", no extra NMS", ""), f3(p["mAP"]), iv(p["mAP_ci"]), d3(dn), dci(dn), dash_or(n, BASE, d3(db)),
                     f3(SUP["A"]["results"][n]["mAP"]), d3(SUP["A"]["results"][n]["mAP_diff_vs_nms"]),
                     p["queries_without_correct"], n0(i["sightings"]), n0(i["raw_tracks"]), i["gt_tracklets_covered"],
                     f"{i['sightings_per_covered_gt_tracklet']:.2f}", i["unlabelled"], i["diagnostics"]["unlabelled_duplicating_a_labelled_sighting"]])
    t["nms"] = table(["Combination without extra NMS", "mAP", "95 % interval", "− same with NMS", "95 % interval", "− baseline", "Metric A",
                      "Metric A − same with NMS", "Queries without a correct sighting", "Sightings", "Raw tracks", "GT tracklets covered",
                      "Sightings per covered GT tracklet", "Unlabelled sightings", "Unlabelled duplicates of a labelled sighting"], rows,
                     ["---", "---:", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    # Section 6
    rows = [[lab(n), x["n"], x["left_out_without_correct"], f3(x["mAP"]), iv(x["mAP_ci"]), f3(x["R1"]), f3(x["R5"])]
            for n in PRIM + SEC for x in [L[n]]]
    t["linking"] = table(["Combination", "Queries", "Left out (no correct sighting in another camera)", "mAP", "95 % interval", "Rank-1",
                          "Recall@5"], rows, ["---", "---:", "---:", "---:", "---", "---:", "---:"])
    # Section 7
    rk = C["ranking"]
    rows = []
    for n in PRIM:
        x = C[n]
        a, b = x["largest_k10_area_minus_uniform_k5_area"], x["largest_k10_area_minus_uniform_k10_area"]
        rows.append([lab(n), f3(x["largest_k10_area"]["mAP"]), f3(x["uniform_k5_area"]["mAP"]), f3(x["uniform_k10_area"]["mAP"]), d3(a), dci(a),
                     d3(b), dci(b), " / ".join(str(rk[k].index(n) + 1) for k in ("largest_k10_area", "uniform_k5_area", "uniform_k10_area"))])
    t["crops"] = table(["Combination", "10 largest (index)", "5 evenly spaced", "10 evenly spaced", "10 largest − 5 evenly spaced",
                        "95 % interval", "10 largest − 10 evenly spaced", "95 % interval", "Rank (10 largest / 5 even / 10 even)"], rows,
                       ["---", "---:", "---:", "---:", "---:", "---", "---:", "---", "---"])
    # Section 8
    rows = []
    for k, name in (("largest_k10_area", "GT tracklets, 10 largest crops, area-weighted (reference)"), ("uniform_k5_area", "GT tracklets, 5 evenly spaced crops"),
                    ("uniform_k10_area", "GT tracklets, 10 evenly spaced crops")):
        x = REF[f"photo_search/{k}"]
        rows.append([name, f3(x["mAP"]), iv(x["mAP_ci"]), f3(x["R1"]), f3(x["R5"]), f3(REF["linking"]["mAP"]) if k == "largest_k10_area" else ""])
    for n, name in ((CHOSEN, f"{lab(CHOSEN)}, NMS 0.40 (rule's choice)"), (BASE, lab(BASE))):
        rows.append([name, f3(P[n]["mAP"]), iv(P[n]["mAP_ci"]), f3(P[n]["R1"]), f3(P[n]["R5"]), f3(L[n]["mAP"])])
    t["gt_reference"] = table(["Gallery", "Photo-search mAP", "95 % interval", "Rank-1", "Recall@5", "Linking mAP"], rows,
                              ["---", "---:", "---", "---:", "---:", "---:"])
    rows = []
    for n in sorted(PRIM, key=lambda n: -SUP["A"]["results"][n]["mAP"]):
        g = REF["metric_A_gap"][n]
        rows.append([lab(n), f3(g["index"]), f3(g["restricted_reference"]), d3(g["total"]), dci(g["total"]), d3(g["ranking_loss"]),
                     dci(g["ranking_loss"]), d3(g["coverage_loss"]), dci(g["coverage_loss"]), I[n]["gt_tracklets_covered"]])
    t["gt_gap"] = table(["Combination", "Metric A", "Restricted reference", "Total gap", "95 % interval", "Ranking loss", "95 % interval",
                         "Coverage loss", "95 % interval", "GT tracklets covered"], rows,
                        ["---", "---:", "---:", "---:", "---", "---:", "---", "---:", "---", "---:"])
    # Section 9
    rows = []
    for n in PRIM:
        x = T[n]
        cand = sum(int(v["detail"].split()[0]) for v in B[n]["per_camera"]["embeddings"].values())
        rows.append([lab(n), f"{x['detection_seconds']:.1f}", f"{x['tracking_seconds']:.1f}", f"{x['filter_seconds']:.1f}", f"{x['crops_seconds']:.1f}",
                     f"{x['embedding_seconds']:.1f}", f"{x['index_seconds']:.1f}", f"{x['total_seconds']:.1f}", n0(cand)])
    t["timing"] = table(["Combination", "Detection (shared)", "Tracking", "Tracklet filter", "Crops", "Embedding", "Index", "Total", "Candidate crops"],
                        rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    rows = []
    for det in common.DETECTORS:
        x = next(T[n] for n in PRIM if common.parse(n)[0] == det)
        b = B[x["detection_from"]]
        fps = []
        for cm, v in sorted(b["per_camera"]["detections"].items()):
            a, z = v["detail"].split("frames ")[1].split("-")
            fps.append(f"{(int(z) - int(a) + 1) / v['seconds']:.1f}")
        g = x["gpu_detection"]
        rows.append([common.DET_LABEL[det], f"{x['detection_seconds']:.1f} s", f"{x['detection_fps']:.1f}", *fps,
                     f"{g['sm_clock_mhz_median']:,.0f} MHz / {g['temperature_c_max']:.1f} °C"])
    t["detection_speed"] = table(["Detector", "Detection stage", "Frames/s over the stage", "c006 (includes model loading)", "c007", "c008", "c009",
                                  "GPU during detection: median SM clock / highest temperature"], rows,
                                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"])
    return t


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
