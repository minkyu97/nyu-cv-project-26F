"""Figures of README.md from results/eval.json and results/settings.json. CPU only; called at the end of evaluate.py.

  uv run python plot_results.py                       # -> results/figures/fig1_selection.png ... fig4_threshold.png
  uv run python plot_results.py --out results/xcam_dba     # the same for a re-run (README, Section 2.8) -> results/xcam_dba/figures/
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # categorical slots 1-5, validated (adjacent pairs, light surface)
MARKERS = ("o", "s", "^", "D", "v")  # secondary encoding of the series
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_PANELS = (("components", None, "Connected components"), ("average", None, "Average linkage"), ("mutual_knn", 2, "Mutual 2-NN"),
                 ("mutual_knn", 3, "Mutual 3-NN"), ("mutual_knn", 5, "Mutual 5-NN"))


def gap_label(g):
    return "no time gate" if g is None else f"gap ≤ {g:g} s"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


FIG_DIR = [common.FIGURES]  # set by main()


def save(fig, name):
    os.makedirs(FIG_DIR[0], exist_ok=True)
    path = os.path.join(FIG_DIR[0], name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fig_selection(R, sets):
    """Primary metric against the linking threshold, one panel per method, one line per time gate; group score of the
    selected setting."""
    chosen, best = R["selection"]["chosen_setting"], R["selection"]["best_setting"]
    gs = chosen["group_score"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
    for ax, (m, k, title) in zip(axes, METHOD_PANELS):
        for i, gap in enumerate(common.GAPS):
            pts = sorted((s["threshold"], s["primary"]) for s in sets if s["method"] == m and s["k"] == k and s["gap"] == gap
                         and s["group_score"] == gs)
            ax.plot(*zip(*pts), color=SERIES[i], marker=MARKERS[i], markersize=4, linewidth=2, label=gap_label(gap))
        for s, mk, lab, off, ha in ((chosen, "o", "selected", (6, -16), "left"), (best, "*", "best", (-8, 8), "right")):
            if s["method"] == m and s["k"] == k:
                v = next(x["primary"] for x in sets if x["name"] == common.name(s))
                ax.plot(s["threshold"], v, marker=mk, markersize=13 if mk == "*" else 11, markerfacecolor="none", markeredgecolor=INK,
                        markeredgewidth=1.5, linestyle="none")
                ax.annotate(lab, (s["threshold"], v), xytext=off, textcoords="offset points", fontsize=8, color=INK, ha=ha)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Linking threshold", fontsize=9, color=INK2)
        ax.set_ylim(0.3, 0.9)
        style(ax)
    axes[0].set_ylabel("F1 of the first suggestion", fontsize=9, color=INK2)
    axes[-1].legend(fontsize=8, frameon=False, loc="lower left")
    return save(fig, "fig1_selection.png")


def fig_linking_quality(R):
    """B-cubed F1 of the linkings against the threshold, without a gate and with the 10 s gate."""
    q = R["linking_quality"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, gap in zip(axes, (None, 10.0)):
        for i, (m, k, title) in enumerate(METHOD_PANELS):
            pts = [(t, q[common.linking_name(dict(method=m, k=k, threshold=t, gap=gap))]["bcubed_f1"]) for t in common.THRESHOLDS]
            ax.plot(*zip(*pts), color=SERIES[i], marker=MARKERS[i], markersize=4, linewidth=2, label=title)
        ax.set_title(gap_label(gap).capitalize(), fontsize=10, color=INK)
        ax.set_xlabel("Linking threshold", fontsize=9, color=INK2)
        style(ax)
    axes[0].set_ylabel("B-cubed F1 (labelled sightings)", fontsize=9, color=INK2)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    return save(fig, "fig2_linking_quality.png")


def fig_baselines(R):
    """Selected setting and baselines: F1 of the first suggestion and majority-correct share, with 95 % intervals."""
    rows = [(f"Selected: {common.label(R['selection']['chosen_setting'])}".replace(", group score", ",\ngroup score"),
             R["settings_summary"][R["selection"]["chosen"]])]
    names = {"threshold_timeline": f"(i) Threshold timeline, τ = {R['baselines']['threshold_timeline']['tau']:.2f} (tuned on S02)",
             "best_per_camera": "(ii) Best hit per camera", "first_hit": "(iii) First hit"}
    rows += [(names[n], R["baselines"][n]) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
    for ax, (key, cik, title) in zip(axes, (("primary", "primary_ci", "F1 of the first suggestion"),
                                             ("first_maj", "first_maj_ci", "First suggestion majority-correct"))):
        for y, (lab, v) in enumerate(rows[::-1]):
            lo, hi = v[cik]
            ax.plot([lo, hi], [y, y], color=SERIES[0], linewidth=2)
            ax.plot(v[key], y, marker="o", markersize=7, color=SERIES[0], markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{v[key]:.3f}", (hi, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlim(0.5, 1.0)
        style(ax)
    return save(fig, "fig3_baselines.png")


def fig_threshold(R):
    """Primary metric against an evaluation threshold: selected setting and baselines (tau of (i) fixed)."""
    sw = R["threshold_sweep"]
    if not sw:
        return None
    ts = sorted(sw, key=float)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    series = (("selected", "Selected setting"), ("threshold_timeline", "(i) Threshold timeline"), ("best_per_camera", "(ii) Best hit per camera"),
              ("first_hit", "(iii) First hit"))
    for i, (k, lab) in enumerate(series):
        ax.plot([float(t) for t in ts], [sw[t][k] for t in ts], color=SERIES[i], marker=MARKERS[i], markersize=5, linewidth=2, label=lab)
    ax.set_xlabel('Evaluation ("Not found") threshold', fontsize=9, color=INK2)
    ax.set_ylabel("F1 of the first suggestion", fontsize=9, color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    style(ax)
    return save(fig, "fig4_threshold.png")


def main(out=None):
    """Figures of the results in `out` (default results/) into <out>/figures."""
    out = out or common.OUT
    FIG_DIR[0] = os.path.join(out, "figures")
    R = common.load_json("eval.json", out)
    sets = common.load_json("settings.json", out)["settings"]
    for p in (fig_selection(R, sets), fig_linking_quality(R), fig_baselines(R), fig_threshold(R)):
        if p:
            print("saved", p)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="result directory (default: results/)")
    args = ap.parse_args()
    main(os.path.abspath(args.out) if args.out else None)
