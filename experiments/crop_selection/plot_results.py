"""Report figures (results/figures/) from results/eval_crops_gt.json, results/eval_crops_yolo.json, results/embed_*.json and
the per-query AP cache (cache/eval_ap_crops_gt.npz, written by evaluate.py) for paired confidence intervals.

  .venv/bin/python plot_results.py

Colours: selection methods uniform blue, largest orange, untruncated aqua, quality yellow (validated categorical slots 1-4,
each with its own marker as a second cue; the report tables give the same numbers); models in the cost figure use the same
slots in model order; neutral grey for references (the baseline, zero lines).
"""
import json
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import CACHE, OUT  # noqa: E402

SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # validated categorical slots 1-4
SEL_COL = dict(zip(("uniform", "largest", "untruncated", "quality"), SLOTS))
SEL_MARK = dict(uniform="o", untruncated="s", largest="^", quality="D")
SEL_LABEL = dict(uniform="uniform", untruncated="uniform, untruncated", largest="largest", quality="quality")
MODEL_LABEL = dict(siglip2_b="SigLIP2-B (generic)", clipreid="CLIP-ReID (VeRi-776)", siglip2_reid="SigLIP2-ReID (reference)")
PROTO_LABEL = dict(img="Photo search (one crop vs tracklets)", trk="Cross-camera linking (tracklet vs tracklets)")
AGG_LABEL = dict(mean="mean", area="area-weighted", quality="quality-weighted", trimmed="trimmed", max="max")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
rng = np.random.default_rng(0)


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def tidy(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIG, name))


def cname(c):
    return f"{c[0]}_k{c[1]}_{c[2]}"


E = load("eval_crops_gt.json")
Y = load("eval_crops_yolo.json")
AP = dict(np.load(os.path.join(CACHE, "eval_ap_crops_gt.npz")))
MODELS = list(E["models"])
KS = E["ks"]
TEST = E["test"]
DEFAULT = E["default"]
RULE = cname(E["rule_choice"]["config"])  # the setting chosen by the selection rule (not the final recommendation of the report)
RULE_LABEL = ", ".join(str(v) for v in E["rule_choice"]["config"])  # e.g. "largest, 3, area"


def paired(model, a, b, scen=TEST, proto="img", kind_a="orig", kind_b="orig"):
    """Paired cluster bootstrap of mAP(a) - mAP(b) -> (difference, low, high)."""
    x, y = AP[f"{model}|{kind_a}|{scen}|{proto}|{a}"], AP[f"{model}|{kind_b}|{scen}|{proto}|{b}"]
    W = AP[f"{model}|B|{scen}|{proto}"]  # cluster-bootstrap weights (resamples x queries), see evaluate.py
    d = (W @ (x - y)) / W.sum(1)
    return x.mean() - y.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


# ── Figure 3: number of crops x selection x aggregation (mean vs area-weighted), test scenario ────────────────
# quality behaves like largest and untruncated like uniform (report tables), so the figure shows uniform and largest only
fig, axes = plt.subplots(2, len(MODELS), figsize=(3.3 * len(MODELS), 5.6), sharex=True)
xs = np.arange(len(KS))
for j, m in enumerate(MODELS):
    for i, proto in enumerate(("img", "trk")):
        ax = axes[i, j]
        g = E["models"][m]["grid"][TEST][proto]
        for sel in ("uniform", "largest"):
            for agg, ls, mfc in (("mean", "--", SURF), ("area", "-", None)):
                r = [g[f"{sel}_k{k}_{agg}"] for k in KS]
                y = np.array([v["mAP"] for v in r])
                lo, hi = np.array([v["mAP_ci"][0] for v in r]), np.array([v["mAP_ci"][1] for v in r])
                if agg == "area":
                    ax.fill_between(xs, lo, hi, color=SEL_COL[sel], alpha=0.12, lw=0)
                ax.plot(xs, y, color=SEL_COL[sel], lw=2 if agg == "area" else 1.4, ls=ls, marker=SEL_MARK[sel], ms=5,
                        mfc=mfc or SEL_COL[sel], label=f"{SEL_LABEL[sel]}, {AGG_LABEL[agg]}")
        d = g[DEFAULT]
        ax.plot([KS.index(5)], [d["mAP"]], marker="*", ms=13, color=NEUTRAL, mec=INK, mew=0.6, ls="none", zorder=5,
                label="baseline (uniform, 5, area-weighted)")
        tidy(ax)
        ax.set_xticks(xs, [str(k) for k in KS])
        if i == 1:
            ax.set_xlabel("Crops per tracklet (K)")
        if j == 0:
            ax.set_ylabel(f"{'Photo search' if proto == 'img' else 'Linking'} mAP ({TEST})")
        if i == 0:
            ax.set_title(MODEL_LABEL[m], fontsize=9)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8)
fig.suptitle(f"Figure 3. mAP against the number of crops per tracklet ({TEST}; bands: 95 % bootstrap intervals of the area-weighted lines)", fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
save(fig, "fig3_crops_and_selection.png")

# ── Figure 2: aggregation, paired difference to the mean, K = 5 and K = 10 ───────────────────────────────────────
aggs = [a for a in E["aggregations"] if a != "mean"]
fig, axes = plt.subplots(2, len(MODELS), figsize=(3.3 * len(MODELS), 5.4), sharey="row")
for j, m in enumerate(MODELS):
    for i, proto in enumerate(("img", "trk")):
        ax = axes[i, j]
        ax.axhline(0, color=NEUTRAL, lw=1)
        for o, (sel, k) in enumerate((("uniform", 5), ("uniform", 10), ("largest", 5))):
            col = SEL_COL[sel]
            for a_i, a in enumerate(aggs):
                d, lo, hi = paired(m, f"{sel}_k{k}_{a}", f"{sel}_k{k}_mean", proto=proto)
                x = a_i + (o - 1) * 0.22
                ax.errorbar(x, d, yerr=[[d - lo], [hi - d]], fmt=SEL_MARK[sel], color=col, ms=5, lw=1.4, capsize=0,
                            mfc=col if k == 5 else SURF, label=f"{SEL_LABEL[sel]}, K = {k}" if a_i == 0 else None)
        tidy(ax)
        ax.set_xticks(range(len(aggs)), [AGG_LABEL[a] for a in aggs], rotation=20)
        if j == 0:
            ax.set_ylabel(f"Δ{'photo search' if proto == 'img' else 'linking'} mAP vs mean")
        if i == 0:
            ax.set_title(MODEL_LABEL[m], fontsize=9)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8)
fig.suptitle(f"Figure 2. Aggregation methods: mAP difference to the plain mean of the same crops ({TEST}; 95 % paired bootstrap intervals)", fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
save(fig, "fig2_aggregation.png")

# ── Figure 4: background removal (GT boxes, test scenario; detected tracklets if available) ──────────────────────
rows = []
for m in MODELS:
    for proto in ("img", "trk"):
        for c, lab in ((DEFAULT, "baseline"), (RULE, f"rule ({RULE_LABEL})")):
            b = E["models"][m]["background"][TEST][proto][c]["mAP_diff_vs_original"]
            rows.append((m, proto, lab, "GT boxes", *b))
            if Y is not None:
                key = f"{proto}/{'default' if lab == 'baseline' else 'rule_choice'}/background_removed"
                if key in Y["models"][m]:
                    rows.append((m, proto, lab, "detected (YOLO26x)", *Y["models"][m][key]["mAP_diff_vs_original"]))
fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.32 * len(rows) / 2 + 1.4), sharey=True)
for ax, proto in zip(axes, ("img", "trk")):
    sub = [r for r in rows if r[1] == proto]
    for y, (m, _, lab, box, d, lo, hi) in enumerate(sub):
        col = SLOTS[0] if box == "GT boxes" else SLOTS[1]
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o" if lab == "baseline" else "s", color=col, ms=5, lw=1.4,
                    mfc=SURF if lab == "baseline" else col)
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_yticks(range(len(sub)), [f"{MODEL_LABEL[m].split(' (')[0]}, {lab}, {box}" for m, _, lab, box, *_ in sub], fontsize=7.5)
    ax.invert_yaxis()
    tidy(ax, "x")
    ax.set_title(PROTO_LABEL[proto], fontsize=9)
    ax.set_xlabel("ΔmAP, background removed − original")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
fig.suptitle(f"Figure 4. Effect of removing the background with YOLO26x-seg ({TEST}; 95 % paired bootstrap intervals)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "fig4_background.png")

# ── Figure 5: cost against accuracy (selection and aggregation of the rule's choice, K varied) ─────────────────
speed = load("embed_crops_gt.json")
if speed:
    sel, _, agg = E["rule_choice"]["config"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for ax, proto in zip(axes, ("img", "trk")):
        for col, m in zip(SLOTS, MODELS):
            g = E["models"][m]["grid"][TEST][proto]
            ms = [1000 * k / speed["images_per_s"][m] for k in KS]
            y = [g[f"{sel}_k{k}_{agg}"]["mAP"] for k in KS]
            ax.plot(ms, y, color=col, lw=2, marker="o", ms=5, label=MODEL_LABEL[m])
            for x_, y_, k in zip(ms, y, KS):
                if k in (1, 5, 30):
                    ax.annotate(f"K={k}", (x_, y_), xytext=(0, 6), textcoords="offset points", fontsize=7, color=INK2, ha="center")
        ax.set_xscale("log")
        ax.set_xticks([3, 10, 30, 100], ["3", "10", "30", "100"])
        tidy(ax, "both")
        ax.set_xlabel(f"Embedding time per tracklet (ms, {speed['gpu']})")
        ax.set_ylabel(f"{'Photo search' if proto == 'img' else 'Linking'} mAP ({TEST})")
        ax.set_title(PROTO_LABEL[proto], fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Figure 5. Accuracy against embedding cost ({SEL_LABEL[sel]} selection, {AGG_LABEL[agg]} aggregation; crops already decoded)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig5_cost.png")

# ── Figure 6: differences to the baseline on GT and on detected tracklets (Part 2) ──────────────────────
if Y is not None:
    picks = (("single_middle", "uniform, 1"), ("uniform_k10_area", "uniform, 10, area"), ("rule_choice", f"{RULE_LABEL} (rule)"),
             ("largest_k10_area", "largest, 10, area"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.3 * len(MODELS) * len(picks) + 1.5), sharey=True)
    for ax, proto in zip(axes, ("img", "trk")):
        labels = []
        for y, (m, (key, lab)) in enumerate((m, pk) for m in MODELS for pk in picks):
            det = Y["models"][m][f"{proto}/{key}/original"]
            d, lo, hi = paired(m, cname(det["config"]), DEFAULT, proto=proto)
            ax.errorbar(d, y - 0.15, xerr=[[d - lo], [hi - d]], fmt="o", color=SLOTS[0], mfc=SURF, ms=5, lw=1.4,
                        label="GT tracklets" if y == 0 else None)
            d, lo, hi = det["mAP_diff_vs_default"]
            ax.errorbar(d, y + 0.15, xerr=[[d - lo], [hi - d]], fmt="o", color=SLOTS[1], ms=5, lw=1.4,
                        label="detected tracklets (YOLO26x + ByteTrack)" if y == 0 else None)
            labels.append(f"{MODEL_LABEL[m].split(' (')[0]}: {lab}")
        for yy in range(len(picks), len(labels), len(picks)):
            ax.axhline(yy - 0.5, color=GRID, lw=0.8)
        ax.axvline(0, color=NEUTRAL, lw=1)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.invert_yaxis()
        tidy(ax, "x")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
        ax.set_title(PROTO_LABEL[proto], fontsize=9)
        ax.set_xlabel("ΔmAP vs baseline (uniform, 5, area-weighted)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=8)
    fig.suptitle(f"Figure 6. Differences to the baseline on GT tracklets and on detected tracklets ({TEST}; 95 % paired bootstrap intervals)", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, "fig6_detected_tracklets.png")

# ── Figure 1: crops chosen by each selection method for one tracklet (K = 5) ────────────────────────────────────
index = json.load(open(os.path.join(CACHE, "crops_gt", f"index_{TEST}.json")))
groups = {}
for r in index:
    if r["role"] == "pool":
        groups.setdefault((r["cam"], r["tid"]), []).append(r)
best_key, best_score = None, -1
for k, rs in groups.items():  # a tracklet that shows the differences: full pool, some truncated crops, large size range
    a = np.array([r["area"] for r in rs])
    t = np.mean([r["truncated"] for r in rs])
    if len(rs) == 30 and 0.15 <= t <= 0.4:
        s = a.max() / a.min()
        if s > best_score:
            best_key, best_score = k, s
if best_key:
    rs = sorted(groups[best_key], key=lambda r: r["frame"])
    area = np.array([r["area"] for r in rs])
    trunc = np.array([r["truncated"] for r in rs])
    sh = np.array([r["sharpness"] for r in rs])
    q = area * np.where(trunc, 0.3, 1.0) * np.sqrt(sh / sh.max())
    n, K = len(rs), 5
    ok = np.where(~trunc)[0]
    picks = dict(uniform=((np.arange(K) + 0.5) * n / K).astype(int), untruncated=ok[((np.arange(K) + 0.5) * len(ok) / K).astype(int)],
                 largest=np.sort(np.argsort(-area, kind="stable")[:K]), quality=np.sort(np.argsort(-q, kind="stable")[:K]))
    fig, axes = plt.subplots(4, K, figsize=(1.7 * K, 1.75 * 4))
    for i, (sel, idx) in enumerate(picks.items()):
        for j, t in enumerate(idx):
            ax = axes[i, j]
            im = cv2.cvtColor(cv2.imread(os.path.join(CACHE, "crops_gt", rs[t]["path"])), cv2.COLOR_BGR2RGB)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(SEL_COL[sel])
                sp.set_linewidth(2)
            ax.set_title(f"frame {rs[t]['frame']}" + (" · truncated" if trunc[t] else ""), fontsize=6.5, color=INK2)
        axes[i, 0].set_ylabel(SEL_LABEL[sel], fontsize=8)
    fig.suptitle(f"Figure 1. Crops chosen by each selection method (K = 5), {TEST} camera {best_key[0]}, vehicle {best_key[1]}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG, "fig1_selection_examples.jpg"), dpi=130, bbox_inches="tight", pil_kwargs=dict(quality=88))
    plt.close(fig)
    print("saved", os.path.join(FIG, "fig1_selection_examples.jpg"))
