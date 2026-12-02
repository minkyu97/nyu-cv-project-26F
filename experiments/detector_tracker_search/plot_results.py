"""Report figures (results/figures/) from results/eval.json. CPU only. Figure 5 shows the supplementary metrics, which were
added after the first results.

  uv run python plot_results.py

Colours: trackers ByteTrack blue, BoT-SORT orange, FastTrack aqua, TrackTrack yellow (the validated categorical slots 1-4 of
experiments/crop_selection), each tracker with its own marker as a second cue; filled markers = NMS at IoU 0.40 before
tracking, hollow markers = no extra NMS; neutral grey for references (zero lines). The report tables
give the same numbers.
"""
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import common  # noqa: E402

SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # validated categorical slots 1-4
TRK_COL = dict(zip(common.TRACKERS, SLOTS))
TRK_MARK = dict(bytetrack="o", botsort="s", fasttrack="^", tracktrack="D")
FIG = os.path.join(common.OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
R = common.load_json("eval.json")
BASE = R["baseline"]
CHOSEN = R["selection_rule"]["chosen"]
# rows: detector x tracker, top to bottom; each row holds the NMS (filled) and the no-NMS (hollow) variant
ROWS = [(d, t) for d in common.DETECTORS for t in common.TRACKERS]
Y = {r: len(ROWS) - 1 - i - (0.6 if r[0] == "rtdetrv2_r50" else 0) for i, r in enumerate(ROWS)}


def tidy(ax, grid="x"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIG, name))


def row_labels(ax):
    ax.set_yticks([Y[r] for r in ROWS], [f"{common.DET_LABEL[d]} + {common.TRK_LABEL[t]}" for d, t in ROWS])
    ax.set_ylim(min(Y.values()) - 0.7, max(Y.values()) + 0.7)


def mark(ax, x, y, c, lo=None, hi=None, ms=7, z=3):
    det, nms, trk = c
    col = TRK_COL[trk]
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", alpha=0.9 if nms else 0.55, zorder=z - 1)
    ax.plot([x], [y], marker=TRK_MARK[trk], ms=ms, color=col, mfc=col if nms else SURF, mec=col, mew=1.6, ls="none", zorder=z)


def legend(fig, extra=()):
    h = [Line2D([], [], marker=TRK_MARK[t], color=TRK_COL[t], ls="none", ms=7, label=common.TRK_LABEL[t]) for t in common.TRACKERS]
    h += [Line2D([], [], marker="o", color=INK2, mfc=INK2, ls="none", ms=7, label="NMS at IoU 0.40 before tracking"),
          Line2D([], [], marker="o", color=INK2, mfc=SURF, mew=1.6, ls="none", ms=7, label="no extra NMS")]
    h += list(extra)
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), 4), frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8)


def offsets(c):
    return 0.17 if c[1] else -0.17  # NMS variant above, no-NMS variant below the row centre


# ── Figure 1: photo-search mAP with 95 % intervals, and the paired difference to the baseline ─────────────────────
P = R["photo_search"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, gridspec_kw=dict(width_ratios=(1.15, 1)))
for c in common.ALL:
    n = common.name(c)
    y = Y[(c[0], c[2])] + offsets(c)
    mark(axes[0], P[n]["mAP"], y, c, *P[n]["mAP_ci"])
    if n != BASE:
        d = P[n]["mAP_diff_vs_baseline"]
        mark(axes[1], d["diff"], y, c, *d["ci"])
yb = Y[("yolo26x", "bytetrack")] + offsets(common.BASELINE)
axes[0].annotate("baseline", (P[BASE]["mAP_ci"][0], yb), xytext=(-6, -3), textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
yc = Y[(common.parse(CHOSEN)[0], common.parse(CHOSEN)[2])] + offsets(common.parse(CHOSEN))
if CHOSEN != BASE:
    axes[0].annotate("chosen by the rule", (P[CHOSEN]["mAP_ci"][0], yc), xytext=(-6, -3), textcoords="offset points", fontsize=7.5, color=INK2,
                     ha="right")
axes[1].axvline(0, color=NEUTRAL, lw=1, zorder=1)
axes[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
for ax in axes:
    tidy(ax)
    ax.axhline((Y[("yolo26x", "tracktrack")] + Y[("rtdetrv2_r50", "bytetrack")]) / 2, color=GRID, lw=0.8)
row_labels(axes[0])
axes[0].set_xlabel("Photo-search mAP (S02, 450 queries)")
axes[1].set_xlabel("mAP difference to the baseline (paired)")
axes[0].set_title("mAP with 95 % bootstrap interval", fontsize=9)
axes[1].set_title("Combination − baseline (YOLO26x + ByteTrack, no NMS)", fontsize=9)
legend(fig)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "fig1_photo_search.png")

# ── Figure 2: index metrics ───────────────────────────────────────────────────────────────────────────────────────
I = R["index"]
metrics = (("gt_tracklets_covered", "GT tracklets covered (of 450)"), ("sightings_per_covered_gt_tracklet", "Sightings per covered GT tracklet"),
           ("merged", "Merged sightings"), ("unlabelled", "Sightings without a GT label"))
fig, axes = plt.subplots(1, len(metrics), figsize=(11.5, 4.2), sharey=True)
for ax, (k, title) in zip(axes, metrics):
    for c in common.ALL:
        mark(ax, I[common.name(c)][k], Y[(c[0], c[2])] + offsets(c), c)
    tidy(ax)
    ax.axhline((Y[("yolo26x", "tracktrack")] + Y[("rtdetrv2_r50", "bytetrack")]) / 2, color=GRID, lw=0.8)
    ax.set_title(title, fontsize=9)
    if k == "merged":
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
row_labels(axes[0])
legend(fig)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "fig2_index_metrics.png")

# ── Figure 3: photo-search mAP against the box-shape error of the tracker (primary combinations) ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), sharey=True)
for ax, (k, xl) in zip(axes, (("share_iou_to_detection_below_0_8", "Share of sighting boxes with IoU < 0.8\nto the best detection of the frame"),
                              ("log_aspect_diff_median", "Median |log aspect-ratio difference|\nbetween sighting box and detection"))):
    for c in common.PRIMARY:
        n = common.name(c)
        x = I[n]["diagnostics"]["box_alignment"][k]
        mark(ax, x, P[n]["mAP"], c, ms=8)
        if n == BASE:
            ax.annotate("baseline", (x, P[n]["mAP"]), xytext=(-8, -3), textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    tidy(ax, grid="both")
    ax.set_xlabel(xl)
axes[0].set_ylabel("Photo-search mAP")
legend(fig)
fig.tight_layout(rect=(0, 0.12, 1, 1))
save(fig, "fig3_box_shape.png")

# ── Figure 4: crop sensitivity, primary combinations ─────────────────────────────────────────────────────────────
C = R["crop_sensitivity"]
settings = (("uniform_k5_area", "5 evenly\nspaced"), ("uniform_k10_area", "10 evenly\nspaced"), ("largest_k10_area", "10 largest\n(index)"))
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
for ax, det in zip(axes, common.DETECTORS):
    for c in common.PRIMARY:
        if c[0] != det:
            continue
        n = common.name(c)
        ys = [C[n][k]["mAP"] for k, _ in settings]
        col = TRK_COL[c[2]]
        ax.plot(range(3), ys, color=col, lw=2, ls="-" if c[1] else "--", zorder=2)
        for i, yv in enumerate(ys):
            mark(ax, i, yv, c)
    tidy(ax, grid="y")
    ax.set_xticks(range(3), [s for _, s in settings])
    ax.set_xlim(-0.3, 2.3)
    ax.set_title(common.DET_LABEL[det], fontsize=9)
axes[0].set_ylabel("Photo-search mAP (area-weighted mean)")
legend(fig, extra=[Line2D([], [], color=INK2, lw=2, ls="--", label="baseline (dashed line)")])
fig.tight_layout(rect=(0, 0.13, 1, 1))
save(fig, "fig4_crop_sensitivity.png")

# ── Figure 5: the primary metric and the supplementary metrics (added after the first results), primary combinations ────
SUP = R["supplementary"]
panels = (("primary", "Primary metric\n(pre-registered)"), ("A", "A: GT-tracklet-normalised"), ("B", "B: fragments as positives,\nmissed GT tracklets counted"),
          ("B_max", "B′: variant of B\n(divided by the larger count)"))
fig, axes = plt.subplots(1, len(panels), figsize=(12.0, 4.4), sharey=True)
for ax, (m, title) in zip(axes, panels):
    get = (lambda n: P[n]) if m == "primary" else (lambda n, m=m: SUP[m]["results"][n])
    for c in common.PRIMARY:
        n = common.name(c)
        mark(ax, get(n)["mAP"], Y[(c[0], c[2])] + offsets(c), c, *get(n)["mAP_ci"])
    choice = R["selection_rule"]["chosen"] if m == "primary" else SUP[m]["rule"]["chosen"]
    cc = common.parse(choice)
    ax.plot([get(choice)["mAP"]], [Y[(cc[0], cc[2])] + offsets(cc)], marker="o", ms=17, mfc="none", mec=INK, mew=1.2, ls="none", zorder=4)
    tidy(ax)
    ax.axhline((Y[("yolo26x", "tracktrack")] + Y[("rtdetrv2_r50", "bytetrack")]) / 2, color=GRID, lw=0.8)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("Photo-search mAP")
row_labels(axes[0])
legend(fig, extra=[Line2D([], [], marker="o", ms=12, mfc="none", mec=INK, mew=1.2, ls="none", label="rule's choice under the metric")])
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "fig5_metrics.png")
