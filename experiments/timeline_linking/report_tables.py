"""The tables of README.md, generated from results/eval.json and results/settings.json. CPU only.

  uv run python report_tables.py            # print every table (Markdown)
  uv run python report_tables.py --check    # exit 1 unless every table appears verbatim in README.md

Differences are paired differences (evaluate.py); * marks a difference whose 95 % interval excludes zero. Values are
rounded to three decimals.
"""
import argparse
import os
import sys

import common

R = common.load_json("eval.json")
SETS = {s["name"]: s for s in common.load_json("settings.json")["settings"]}
SEL, BEST = R["selection"], R["selection"]["best"]
CHOSEN = SEL["chosen"]
BASE = (("threshold_timeline", f"(i) Threshold timeline, τ = {R['baselines']['threshold_timeline']['tau']:.2f} (tuned on S02)"),
        ("best_per_camera", "(ii) Best hit per camera"), ("first_hit", "(iii) First hit (added)"))


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def iv(v):
    return f"{v[0]:.3f}–{v[1]:.3f}" if v[0] >= 0 else f"{v[0]:.3f} to {v[1]:.3f}".replace("-", "−")


def d3(d):
    return f"{d['diff']:+.3f}".replace("-", "−") + ("*" if d["significant"] else "")


def dci(v):
    return f"{v[0]:+.3f} to {v[1]:+.3f}".replace("-", "−")


def table(head, rows, align):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def gap(s):
    return "none" if s["gap"] is None else f"{s['gap']:g} s"


def method(s):
    return {"components": "Connected components", "average": "Average linkage", "mutual_knn": f"Mutual {s['k']}-NN"}[s["method"]]


def mark(name, text):
    return f"**{text}**" if name == CHOSEN else text


def tables():
    t = {}
    sel, best = R["settings_summary"][CHOSEN], R["settings_summary"][BEST]
    # Section 1: selected and best setting, baselines
    rows = [[f"**Selected: {common.label(SETS[CHOSEN])}**", f"**{f3(sel['primary'])}**", iv(sel["primary_ci"]), "—", "—",
             f3(sel["first_maj"]), f3(sel["best_f1"]), f"{sel['first_n']:.2f}"]]
    rows.append([f"Best: {common.label(SETS[BEST])}", f3(best["primary"]), iv(best["primary_ci"]), "", "", f3(best["first_maj"]),
                 f3(best["best_f1"]), f"{best['first_n']:.2f}"])
    for n, lab in BASE:
        b, c = R["baselines"][n], R["comparison"][n]["first_f1"]
        rows.append([lab, f3(b["primary"]), iv(b["primary_ci"]), d3(c), dci(c["ci"]), f3(b["first_maj"]), f3(b["best_f1"]), f"{b['first_n']:.2f}"])
    t["summary"] = table(["Timeline", "F1 of the first suggestion", "95 % interval", "Selected − this", "95 % interval",
                          "First suggestion majority-correct", "Best F1 of the first three", "Sightings in the first suggestion"], rows,
                         ["---", "---:", "---", "---:", "---", "---:", "---:", "---:"])
    # Section 3: rule outcome
    cmb = SEL["chosen_minus_best"]
    rows = [["1. Best setting", common.label(SETS[BEST]) + f" ({f3(SETS[BEST]['primary'])})"],
            ["2. Candidates (interval of the difference to the best includes zero)", f"{SEL['candidates']} of {R['grid']['settings']}"],
            ["3(a) Candidates without a time gate", str(SEL["candidates_without_gate"])],
            ["3(b) … of them with connected components", str(SEL["candidates_components_without_gate"])],
            ["Rule's choice", f"**{common.label(SETS[CHOSEN])}** ({f3(SETS[CHOSEN]['primary'])})"],
            ["Choice − best", f"{d3(cmb)} ({dci(cmb['ci'])})"]]
    t["rule"] = table(["Step", "Outcome"], rows, ["---", "---"])
    # Section 3: best setting of each method, without and with a time gate (and the rule's choice if it is not one of them)
    rows = []
    for n in SEL["best_per_method"] + ([] if CHOSEN in SEL["best_per_method"] else [CHOSEN]):
        s = SETS[n]
        lab = method(s) + (" (rule's choice)" if n == CHOSEN else " (best)" if n == BEST else "")
        rows.append([mark(n, lab), gap(s), f"{s['threshold']:.2f}", s["group_score"], mark(n, f3(s["primary"])),
                     "—" if n == BEST else dci(s["ci_vs_best"]), "yes" if s["candidate"] else "no", f3(s["first_precision"]),
                     f3(s["first_recall"]), f3(s["first_majority"]), f3(s["best_of_three_f1"])])
    t["per_method"] = table(["Method", "Time gate", "Threshold", "Group score", "F1 of the first suggestion", "− best, 95 % interval",
                             "Candidate", "Precision", "Recall", "Majority-correct", "Best F1 of the first three"], rows,
                            ["---", "---", "---:", "---", "---:", "---", "---", "---:", "---:", "---:", "---:"])
    # Section 3: group scores of the selected linking
    rows = []
    for g in common.GROUP_SCORES:
        n = common.name(dict(SETS[CHOSEN], group_score=g))
        x = SETS[n]
        rows.append([mark(n, g), mark(n, f3(x["primary"])), dci(x["ci_vs_best"]), "yes" if x["candidate"] else "no", f3(x["first_majority"]),
                     f3(x["best_of_three_f1"])])
    t["group_scores"] = table(["Group score", "F1 of the first suggestion", "− best, 95 % interval", "Candidate", "Majority-correct",
                               "Best F1 of the first three"], rows, ["---", "---:", "---", "---", "---:", "---:"])
    # Section 3: the rule under other bootstrap seeds
    cnt = R["diagnostics"]["rule_under_other_seeds_counts"]
    rows = [[common.label(SETS[n]), v] for n, v in cnt.items()]
    t["seeds"] = table(["Rule's choice under bootstrap seeds 1 to 20", "Seeds"], rows, ["---", "---:"])
    # Section 4: linking quality
    q, rows = R["linking_quality"], []
    lks = [common.linking_name(SETS[CHOSEN])] + [n for n in R["linking_quality_rows"] if n != common.linking_name(SETS[CHOSEN])]
    for n in lks:
        x, s = q[n], next(v for v in SETS.values() if common.linking_name(v) == n)
        lab = f"**{method(s)}, {s['threshold']:.2f}, gate {gap(s)} (rule's choice)**" if n == common.linking_name(SETS[CHOSEN]) else \
            f"{method(s)}, {s['threshold']:.2f}, gate {gap(s)}"
        rows.append([lab, f3(x["pairwise_precision"]), f3(x["pairwise_recall"]), f3(x["pairwise_f1"]), f3(x["bcubed_precision"]),
                     f3(x["bcubed_recall"]), f3(x["bcubed_f1"]), f"{x['vehicles_exact']} ({x['vehicles_exact_share']:.0%})".replace("%", " %"),
                     x["vehicles_exact_without_unlabelled"], f"{x['unlabelled_attached']} of {x['unlabelled']}", x["groups"], x["singletons"],
                     x["groups_with_several_cameras"], x["largest_group"]])
    t["quality"] = table(["Linking (method, threshold, gate)", "Pairwise precision", "Pairwise recall", "Pairwise F1", "B-cubed precision",
                          "B-cubed recall", "B-cubed F1", "Vehicles recovered exactly", "… without an unlabelled sighting",
                          "Unlabelled sightings attached", "Groups", "Singletons", "Groups with several cameras", "Largest group"], rows,
                         ["---"] + ["---:"] * 13)
    g = R["diagnostics"]["gt_time_gaps"]
    rows = [[g["gaps"], *(f"{g['share_at_most'][k]:.1%}".replace("%", " %") for k in ("10", "30", "60", "120")), f"{g['max']:.1f} s",
             f"{g['vehicle_span_median']:.1f} s", f"{g['vehicle_span_max']:.1f} s"]]
    t["gaps"] = table(["Gaps between time-consecutive sightings of one GT vehicle", "≤ 10 s", "≤ 30 s", "≤ 60 s", "≤ 120 s", "Largest gap",
                       "Time span of a vehicle (median)", "Largest time span"], rows, ["---:"] * 8)
    # Section 5: selected against the baselines
    rows = []
    for n, lab, v in [(CHOSEN, "**Selected setting**", sel)] + [(n, lab, R["baselines"][n]) for n, lab in BASE]:
        rows.append([lab, f3(v["first_p"]), f3(v["first_r"]), f3(v["primary"]), f3(v["first_maj"]), f3(v["first_p_lab"]),
                     f3(v["best_p"]), f3(v["best_r"]), f3(v["best_f1"]), f3(v["best_maj"]), f"{v['first_n']:.2f}", f"{v['first_cams']:.2f}",
                     f"{v['offered_without_correct']} of {v['queries_without_correct']}"])
    t["baselines"] = table(["Timeline", "First: precision", "First: recall", "First: F1", "First: majority-correct",
                            "First: precision without unlabelled", "Best of three: precision", "Best of three: recall", "Best of three: F1",
                            "Best of three: majority-correct", "Sightings (first)", "Cameras (first)", "Offered without a correct sighting"], rows,
                           ["---"] + ["---:"] * 12)
    rows = []
    for n, lab in BASE:
        c = R["comparison"][n]
        rows.append([f"Selected − {lab}"] + [f"{d3(c[k])} ({dci(c[k]['ci'])})" for k in ("first_f1", "first_p", "first_r", "first_maj", "best_f1", "best_maj")])
    t["differences"] = table(["Difference", "First: F1", "First: precision", "First: recall", "First: majority-correct", "Best of three: F1",
                              "Best of three: majority-correct"], rows, ["---"] + ["---"] * 6)
    # Section 6: evaluation threshold
    sw = R["threshold_sweep"]
    rows = [[k, f3(v["selected"]), v["selected_no_suggestion"], v["selected_offered_without_correct"], f3(v["threshold_timeline"]),
             f3(v["best_per_camera"]), f3(v["first_hit"])] for k, v in sorted(sw.items(), key=lambda kv: float(kv[0]))]
    t["threshold"] = table(["Evaluation threshold", "Selected: F1 of the first suggestion", "Selected: queries with a correct sighting and no suggestion",
                            "Selected: queries without a correct sighting offered a suggestion (of 3)", "(i) Threshold timeline",
                            "(ii) Best hit per camera", "(iii) First hit"], rows, ["---:", "---:", "---:", "---:", "---:", "---:", "---:"])
    # Section 7: examples
    for i, e in enumerate(R["examples"]):
        rows = []
        for s in e["suggestions"]:
            lab = ", ".join(f"{x['sighting_id'][4:]} ({x['score']:.3f}, rank {x['search_rank']}{', ✓' if x['label'] == e['vehicle'] else ''})" for x in s["sightings"])
            rows.append([s["rank"], " → ".join(s["camera_path"]), s["num_sightings"], s["num_cameras"],
                         f"{s['start_time']:.1f}–{s['end_time']:.1f} s", f3(s["mean_similarity"]), f3(s["score"]),
                         f"{s['correct']} of {e['correct_in_other_cameras']}", lab])
        t[f"example_{i + 1}"] = table(["Suggestion", "Camera path", "Sightings", "Cameras", "Time span", "Mean similarity", "Group score",
                                       "Correct", "Sightings (score, search rank, ✓ correct)"], rows,
                                      ["---:", "---", "---:", "---:", "---", "---:", "---:", "---", "---"])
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
