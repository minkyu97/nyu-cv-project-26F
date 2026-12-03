"""Report figures (results/figures/) from results/comparison.json, results/threshold.json and, once it exists,
results/s05.json. CPU only.

  uv run python plot_results.py

Colours: the validated categorical slots of experiments/crop_selection and experiments/detector_tracker_search (blue,
orange, aqua); present = blue, absent = orange; S02 solid, S05 dashed; neutral grey for references (zero lines, the
rule's minimum gain, thresholds). The report tables give the same numbers.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import matching  # noqa: E402

SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FIG = os.path.join(common.OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
C = common.load_json("comparison.json")
T = common.load_json("threshold.json")
S5 = common.load_json("s05.json")
OC = common.load_json("own_camera_removed.json")


def tidy(ax, grid="x"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIG, name))


def fig_methods():
    """Cross-validated differences to cosine (primary mAP, Rank-1, AUROC) with 95 % intervals; full-S02 optimum as a tick."""
    ms = [m for m in matching.SIMPLICITY if m != "cosine"]
    y = np.arange(len(ms))[::-1]
    chosen = C["outcome"]["chosen"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, key, title, ref in ((axes[0], "mAP", "Primary photo-search mAP − cosine", 0.010), (axes[1], "R1", "Rank-1 − cosine", None),
                                (axes[2], "auroc", "Present / absent AUROC − cosine", None)):
        ax.axvline(0, color=NEUTRAL, lw=1)
        if ref:
            ax.axvline(ref, color=NEUTRAL, lw=1, ls=(0, (3, 3)))
            ax.text(ref, len(ms) - 0.4, " +0.010 (rule)", color=INK2, fontsize=7.5, va="bottom")
        for yi, m in zip(y, ms):
            d = C["methods"][m]["cv"]["vs_cosine"][key]
            f = C["methods"][m]["full"]["vs_cosine"][key]
            col = BLUE if m == chosen else INK2
            ax.plot(d["ci"], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(d["diff"], yi, "o", ms=6, color=col, mec=SURF, mew=1.5, zorder=3)
            ax.plot(f["diff"], yi, "|", ms=9, mew=1.5, color=ORANGE, zorder=3)
        ax.set_title(title, fontsize=9, loc="left")
        tidy(ax)
    axes[0].set_yticks(y, [matching.LABEL[m] for m in ms])
    axes[0].set_ylim(-0.7, len(ms) - 0.1)
    h = [plt.Line2D([], [], color=INK2, marker="o", lw=2, ms=6, mec=SURF, label="cross-validated, 95 % interval"),
         plt.Line2D([], [], color=ORANGE, marker="|", lw=0, ms=9, mew=1.5, label="full-S02 optimum")]
    fig.legend(handles=h, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.6, -0.06))
    fig.tight_layout()
    save(fig, "fig1_methods.png")


def fig_scores():
    """Decision-score distributions of present and absent queries (S02, chosen method) and the ROC curve."""
    t = T["threshold"]
    d = T["distributions"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.7, 1]))
    lo = min(min(d["absent"]), min(d["present"]))
    bins = np.linspace(np.floor(lo * 20) / 20, 1.0, 41)
    a1.hist(d["present"], bins=bins, histtype="step", lw=2, color=BLUE, label=f"present ({len(d['present'])})")
    a1.hist(d["absent"], bins=bins, histtype="step", lw=2, color=ORANGE, label=f"absent, leave-vehicle-out ({len(d['absent'])})")
    if OC:
        a1.hist(OC["threshold"][C["outcome"]["chosen"]]["distributions"]["present"], bins=bins, histtype="step", lw=1.5, color=BLUE,
                ls=(0, (2, 2)), label="present, own camera removed from the gallery (supplementary)")
    for j, x in enumerate(d["missing"]):
        a1.plot([x, x], [0, 3], color=INK2, lw=1.5, label=f"missing ({len(d['missing'])})" if j == 0 else None)
    a1.axvline(t, color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    a1.text(t, a1.get_ylim()[1] * 0.97, f" threshold {t:.2f}", color=INK2, fontsize=7.5, va="top")
    a1.set_xlabel("Decision score: best score over the other cameras")
    a1.set_ylabel("Queries")
    a1.legend(frameon=False, fontsize=7.5, loc="upper left")
    tidy(a1, "y")
    a2.plot(T["roc"]["fpr"], T["roc"]["tpr"], color=BLUE, lw=2, label=f"S02, AUROC {T['auroc']:.3f}")
    if S5:
        p, a = np.array(S5["distributions"]["present"]), np.array(S5["distributions"]["absent"])
        cand = np.unique(np.r_[p, a])[::-1]
        fpr = [0.0] + [float(np.mean(a >= c)) for c in cand] + [1.0]
        tpr = [0.0] + [float(np.mean(p >= c)) for c in cand] + [1.0]
        a2.plot(fpr, tpr, color=BLUE, lw=2, ls=(0, (4, 2)), label=f"S05, AUROC {S5['photo_search']['auroc']:.3f}")
    at = T["at_threshold"]
    a2.plot(at["false_found"], at["found"], "o", ms=7, color=INK, mec=SURF, mew=1.5, zorder=4, label=f"S02 at {t:.2f}")
    if S5:
        z = S5["at_frozen_threshold"]
        a2.plot(z["false_found"], z["found"], "s", ms=7, color=INK, mec=SURF, mew=1.5, zorder=4, label=f"S05 at {t:.2f}")
    a2.plot([0, 1], [0, 1], color=NEUTRAL, lw=1)
    a2.set_xlabel("False-found rate (absent)")
    a2.set_ylabel("Found rate (present)")
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1.01)
    a2.legend(frameon=False, fontsize=7.5, loc="lower right")
    tidy(a2, "both")
    fig.tight_layout()
    save(fig, "fig2_scores.png")


def fig_threshold():
    """Found rate, false-found rate and balanced accuracy against the threshold; S02 solid, S05 dashed."""
    p, a = np.array(T["distributions"]["present"]), np.array(T["distributions"]["absent"])
    xs = np.arange(0, 1.0001, 0.005)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    lo_ci, hi_ci = T["threshold_ci"]
    ax.axvspan(lo_ci, hi_ci, color=GRID, alpha=0.6, lw=0)
    ax.axvline(T["threshold"], color=NEUTRAL, lw=1, ls=(0, (3, 3)))
    for pp, aa, ls, sc in [(p, a, "-", "S02")] + ([(np.array(S5["distributions"]["present"]), np.array(S5["distributions"]["absent"]), (0, (4, 2)), "S05")] if S5 else []):
        f = np.array([np.mean(pp >= x) for x in xs])
        ff = np.array([np.mean(aa >= x) for x in xs])
        ax.plot(xs, f, color=BLUE, lw=2, ls=ls, label=f"found rate, present ({sc})")
        ax.plot(xs, ff, color=ORANGE, lw=2, ls=ls, label=f"false-found rate, absent ({sc})")
        ax.plot(xs, (f + 1 - ff) / 2, color=AQUA, lw=2, ls=ls, label=f"balanced accuracy ({sc})")
    ax.text(T["threshold"], 0.02, f" {T['threshold']:.2f}", color=INK2, fontsize=7.5)
    lo = np.floor(min(a.min(), p.min()) * 10) / 10
    ax.set_xlim(max(lo, 0), 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Threshold on the decision score")
    ax.set_ylabel("Share of queries")
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    tidy(ax, "both")
    fig.tight_layout()
    save(fig, "fig3_threshold.png")


if __name__ == "__main__":
    fig_methods()
    fig_scores()
    fig_threshold()
