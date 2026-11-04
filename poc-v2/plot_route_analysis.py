"""Figures of route-analysis.md from the JSON written by analyze_routes.py (no GPU needed).

  .venv/bin/python plot_route_analysis.py     # -> results/figures/route_vehicle345_pairs.png, route_tau_tradeoff.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "results", "figures")
os.makedirs(FIG, exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1, 2 (validated pair)
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})

s05 = json.load(open(os.path.join(RES, "route_analysis_S05_1000.json")))
s02 = json.load(open(os.path.join(RES, "route_analysis_S02_full.json")))

# ── 1) vehicle 345: similarity of every cross-camera pair of its sightings, and what the time prior did ───────────
v = s05["vehicle"]
names = [f"{x['cam']}\n{x['t0']:.0f}–{x['t1']:.0f} s" for x in v["sightings"]]
idx = {f"{x['cam']}#{x['i']}": k for k, x in enumerate(v["sightings"])}
n, tau = len(names), s05["tau"]
M = np.full((n, n), np.nan)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for p in v["pairs"]:
    a, b = sorted((idx[p["a"]], idx[p["b"]]))
    M[b, a] = p["sim"]
im = ax.imshow(M, cmap=SEQ, vmin=0.45, vmax=0.95)
for p in v["pairs"]:
    a, b = sorted((idx[p["a"]], idx[p["b"]]))
    hi = p["sim"] >= tau
    if hi:  # selective labels: only the pairs similar enough to be linked
        ax.add_patch(plt.Rectangle((a - 0.5, b - 0.5), 1, 1, fill=False, ec=INK, lw=2))
        ax.text(a, b - 0.18, f"{p['sim']:.2f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    if not p["pair_prior"]:
        ax.text(a, b + (0.2 if hi else 0), "×", ha="center", va="center", fontsize=10 if hi else 9,
                color="white" if hi or p["sim"] > 0.75 else INK)
ax.set_xticks(range(n), names, fontsize=7)
ax.set_yticks(range(n), names, fontsize=7)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title(f"Vehicle 345: its 9 sightings (time order), similarity of each cross-camera pair\n"
             f"outlined = similarity ≥ τ {tau:.2f} · × = rejected by the current time prior", fontsize=9, color=INK, loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Re-ID similarity", color=INK2)
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "route_vehicle345_pairs.png"), dpi=170)
plt.close(fig)


# ── 2) the tau trade-off: pairwise precision vs recall ─────────────────────────────────────────────────────────
def series(res, prefix, base_name):
    pts = [(res["tau"], r) for r in res["variants"] if r["name"] == base_name]
    pts += [(r["tau"], r) for r in res["variants"] if r["name"].startswith(prefix) and "tau" in r]
    pts.sort(key=lambda x: -x[0])
    return [t for t, _ in pts], [r["pair_recall"] for _, r in pts], [r["pair_precision"] for _, r in pts]


fig, ax = plt.subplots(figsize=(6.4, 4.4))
for f1 in (0.3, 0.4, 0.5, 0.6):  # iso-F1 guides
    r = np.linspace(f1 / 2 + 0.005, 1, 200)
    p = f1 * r / (2 * r - f1)
    ok = (p > 0) & (p <= 1)
    ax.plot(r[ok], p[ok], color=GRID, lw=1, zorder=0)
    y = f1 * 0.71 / (2 * 0.71 - f1)
    if 0.25 < y < 0.9:
        ax.text(0.71, y, f"F1 {f1:.1f}", color=INK2, fontsize=7, va="bottom")
lines = [(s02, "either direction, tau", "prior in either direction", ORANGE, "-", "S02 (validation)", (6, -11)),
         (s05, "either direction, tau", "prior in either direction", BLUE, "-", "S05 (demo), prior in either direction", (6, 4)),
         (s05, "current, tau", s05["variants"][0]["name"], BLUE, "--", "S05 (demo), current prior", None)]
for res, pre, base, col, ls, lab, off in lines:
    t, R, P = series(res, pre, base)
    ax.plot(R, P, ls, color=col, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5, label=lab)
    for ti, ri, pi in zip(t, R, P):
        if off and round(ti, 2) in (0.75, 0.70, 0.65, 0.60):
            ax.annotate(f"τ {ti:.2f}", (ri, pi), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
cur = s05["variants"][0]
ax.scatter([cur["pair_recall"]], [cur["pair_precision"]], s=90, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
ax.annotate("demo today", (cur["pair_recall"], cur["pair_precision"]), xytext=(-62, -14), textcoords="offset points", fontsize=8, color=INK)
ax.set_xlabel("pairwise recall (same-vehicle cross-camera pairs put in one route)")
ax.set_ylabel("pairwise precision (pairs in one route that are the same vehicle)")
ax.set_xlim(0.15, 0.75)
ax.set_ylim(0.25, 0.9)
ax.grid(color=GRID, lw=0.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("Lower τ links more of each vehicle's sightings but merges more different vehicles", fontsize=9, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "route_tau_tradeoff.png"), dpi=170)
plt.close(fig)
print("saved", os.path.join(FIG, "route_vehicle345_pairs.png"), os.path.join(FIG, "route_tau_tradeoff.png"))
