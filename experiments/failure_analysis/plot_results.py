"""Report figures (results/figures/) from the result files. CPU only.

  uv run python plot_results.py --index <final S05 index>     # the index is read for the thumbnails of Figure 6

Colours: the categorical slots of the earlier experiments (blue, orange, aqua) with neutral greys; the report tables give the
same numbers. Figure 5 (representative cases) is written by summarise_labels.py.
"""
import argparse
import collections
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import common  # noqa: E402

SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
BLUE, ORANGE, AQUA, NAVY = "#2a78d6", "#eb6834", "#1baf7a", "#174a87"
FIG = os.path.join(common.OUT, "figures")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
DEC = common.load_json("decomposition.json")
ATT = common.load_json("attributes.json")
TL_DIAG = os.path.join(common.EXP, "..", "timeline_linking", "results", "s05_diagnostics.json")


def tidy(ax, grid="x"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(FIG, name))


def fig_stages():
    """Stage that fails first (shares of all queries) and the decomposition of metric A."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.55))
    rows = [("registered", "0.74"), ("own_camera_removed", "0.74"), ("registered", "0.78"), ("own_camera_removed", "0.78")]
    names = {"registered": "registered", "own_camera_removed": "own camera removed"}
    cls = [("correct", "correct", AQUA), ("threshold", '"Not found"', ORANGE), ("rank_2_5", "first correct at rank 2–5", BLUE),
           ("rank_below_5", "below rank 5", NAVY), ("coverage", "no correct sighting", NEUTRAL)]
    for y, (s, t) in enumerate(rows[::-1]):
        left = 0.0
        for k, lab, col in cls:
            v = DEC[s][t]["stage"][k]["share"]
            a.barh(y, v, left=left, color=col, height=0.62, label=lab if y == 0 else None)
            if v > 0.04:
                a.text(left + v / 2, y, f"{100 * v:.0f}", ha="center", va="center", color="white", fontsize=8)
            left += v
    a.set_yticks(range(len(rows)), [f"{names[s]}, {t}" for s, t in rows[::-1]])
    a.set_xlim(0, 1)
    a.set_xlabel("share of the 1,779 queries")
    a.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.32))
    tidy(a)
    M = DEC["map_decomposition"]
    R = DEC["relaxed_labels_diagnostic"]
    sets = [("registered", "registered", M["registered"]), ("own camera removed", "own", M["own_camera_removed"]),
            ("cosine", "cos", M["cosine"])]
    for y, (lab, _, m) in enumerate(sets[::-1], start=1):
        i, r, f = m["index_A"]["mean"], m["restricted_reference_A"]["mean"], m["reference_A"]["mean"]
        b.plot([i, r], [y, y], color=BLUE, lw=3, solid_capstyle="butt")
        b.plot([r, f], [y, y], color=NEUTRAL, lw=3, solid_capstyle="butt")
        b.plot([i], [y], "o", color=INK, ms=4)
    i, r, f = R["A"]["mean"], R["restricted_reference_A"]["mean"], M["registered"]["reference_A"]["mean"]
    b.plot([i, r], [0, 0], color=BLUE, lw=3, solid_capstyle="butt", label="ranking loss")
    b.plot([r, f], [0, 0], color=NEUTRAL, lw=3, solid_capstyle="butt", label="coverage loss")
    b.plot([i], [0], "o", color=INK, ms=4, label="index")
    b.set_yticks(range(4), ["relaxed GT labels"] + [s[0].replace("own camera removed", "own camera\nremoved") for s in sets[::-1]])
    b.set_xlabel("metric A (S05)")
    b.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    tidy(b)
    save(fig, "fig1_stages.png")


def fig_attributes():
    """Top-1 error rate per bin with 95 % intervals, and the score margin."""
    panels = [("size_Q", "longest side of the query box (px)"), ("n_correct", "correct sightings available"),
              ("occ_Q", "occlusion of the query box"), ("size_C", "size of the best correct sighting (px)"),
              ("W_overlaps_query_vehicle", "wrong candidate overlaps the query vehicle")]
    base = ATT["top1_errors"] / ATT["present"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2))
    for ax, (k, title) in zip(axs.flat, panels):
        bins = [b for b in ATT["bins"][k] if b["queries"] > 0]
        x = np.arange(len(bins))
        v = np.array([b["error_rate"] for b in bins])
        lo = v - np.array([b["ci"][0] for b in bins])
        hi = np.array([b["ci"][1] for b in bins]) - v
        ax.bar(x, v, color=BLUE, width=0.6)
        ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=INK, lw=0.8, capsize=2)
        ax.axhline(base, color=NEUTRAL, ls="--", lw=0.8)
        short = {"above 0 to 0.1": "> 0 to 0.1", "above 0.1 to 0.3": "> 0.1 to 0.3", "above 0.3": "> 0.3"}
        ax.set_xticks(x, [short.get(b["bin"], b["bin"]) for b in bins], fontsize=7.5)
        for xi, b in zip(x, bins):
            ax.text(xi, 0.02, f"n={b['queries']}", ha="center", fontsize=6.5, color="white")
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=8.5)
        tidy(ax, "y")
    axs[0, 0].set_ylabel("Top-1 error rate")
    axs[1, 0].set_ylabel("Top-1 error rate")
    ax = axs[1, 2]
    D = ATT["distributions"]
    names = list(D["margin_errors"])
    x = np.arange(len(names))
    e = np.array([D["margin_errors"][k] for k in names]) / ATT["top1_errors"]
    c = np.array([D["margin_correct"][k] for k in names]) / (ATT["present"] - ATT["top1_errors"])
    ax.bar(x - 0.18, e, width=0.36, color=ORANGE, label="Top-1 errors: s(W) − s(C)")
    ax.bar(x + 0.18, c, width=0.36, color=AQUA, label="correct: s(C) − s(W)")
    ax.set_xticks(x, names, fontsize=7.5)
    ax.set_title("score margin between W and C", fontsize=8.5)
    ax.set_ylabel("share of the queries")
    ax.legend(fontsize=7, frameon=False)
    tidy(ax, "y")
    fig.tight_layout()
    save(fig, "fig2_attributes.png")


def fig_cameras():
    """Top-1 error rate per query camera, and Top-1 errors by query camera and camera of the wrong first sighting."""
    bins = ATT["bins"]["cam_Q"]
    cams = [b["bin"] for b in bins]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    y = np.arange(len(cams))[::-1]
    v = np.array([x["error_rate"] for x in bins])
    a.barh(y, v, color=BLUE, height=0.65)
    a.errorbar(v, y, xerr=[v - [x["ci"][0] for x in bins], np.array([x["ci"][1] for x in bins]) - v], fmt="none", ecolor=INK, lw=0.8, capsize=2)
    for yi, x in zip(y, bins):
        a.text(1.0, yi, f"{x['errors']} / {x['queries']}", va="center", ha="right", fontsize=7, color=INK2)
    a.set_yticks(y, cams)
    a.set_xlim(0, 1)
    a.set_xlabel("Top-1 error rate of the queries from the camera")
    tidy(a)
    M = np.zeros((len(cams), len(cams)))
    pos = {c: i for i, c in enumerate(cams)}
    for p in ATT["error_camera_pairs"]:
        M[pos[p["query"]], pos[p["wrong"]]] = p["errors"]
    im = b.imshow(M, cmap="Blues", vmin=0)
    b.set_xticks(range(len(cams)), cams, rotation=90, fontsize=7)
    b.set_yticks(range(len(cams)), cams, fontsize=7)
    b.set_xlabel("camera of the wrong first sighting")
    b.set_ylabel("query camera")
    for i in range(len(cams)):
        for j in range(len(cams)):
            if M[i, j] >= 8:
                b.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=6.5, color="white")
    fig.colorbar(im, ax=b, shrink=0.8, label="Top-1 errors")
    fig.tight_layout()
    save(fig, "fig3_cameras.png")


def fig_group(index_path):
    """The largest group of the S05 linking: its thumbnails in time order, framed by GT vehicle."""
    from vehicle_search.index import load_index

    diag = json.load(open(TL_DIAG))
    g = diag["largest_groups"][0]["group"]
    idx = load_index(index_path)
    common.check_index(idx)
    lab = json.load(open(os.path.join(index_path, "gt_labels.json")))["labels"]
    rows = sorted(np.flatnonzero(idx.groups == g), key=lambda r: idx.sightings[r]["start_time"])
    d0 = diag["largest_groups"][0]
    if len(rows) != d0["sightings"] or len({idx.sightings[r]["camera"] for r in rows}) != d0["cameras"]:
        raise SystemExit(f"group {g} of this index differs from the group of the timeline_linking diagnostics")
    vehicles = [v for v, _ in collections.Counter(lab[idx.sightings[r]["sighting_id"]] for r in rows if lab[idx.sightings[r]["sighting_id"]] >= 0).most_common()]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#8e44ad", "#c0392b", "#d4a017"]
    colour = {v: cols[k % len(cols)] for k, v in enumerate(vehicles)}
    font = ImageFont.load_default(size=15)
    W, H, per, cap = 180, 135, 8, 40
    n = len(rows)
    canvas = Image.new("RGB", (per * (W + 8) + 8, ((n + per - 1) // per) * (H + cap + 8) + 8 + 30), SURF)
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), f"Group {g} of the S05 linking: {n} sightings, {len({idx.sightings[r]['camera'] for r in rows})} cameras, "
                   f"{len(vehicles)} GT vehicles (frame colour: GT vehicle; grey: no GT label)", fill=INK, font=font)
    for k, r in enumerate(rows):
        s = idx.sightings[r]
        v = lab[s["sighting_id"]]
        im = Image.open(idx.thumbnail(r)).convert("RGB")
        im.thumbnail((W - 8, H - 8))
        x0, y0 = 8 + (k % per) * (W + 8), 38 + (k // per) * (H + cap + 8)
        d.rectangle((x0, y0, x0 + W - 1, y0 + H - 1), outline=colour.get(v, NEUTRAL), width=4)
        canvas.paste(im, (x0 + (W - im.width) // 2, y0 + (H - im.height) // 2))
        d.text((x0, y0 + H + 2), f"{s['camera']}, {s['start_time']:.0f} s", fill=INK, font=font)
        d.text((x0, y0 + H + 19), f"GT {v}" if v >= 0 else "no GT label", fill=colour.get(v, INK2), font=font)
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, "fig6_group.jpg")
    canvas.save(path, "JPEG", quality=82, optimize=True)
    print("saved", path)
    return dict(group=int(g), sightings=n, vehicles=[int(v) for v in vehicles])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    fig_stages()
    fig_attributes()
    fig_cameras()
    print(fig_group(args.index))


if __name__ == "__main__":
    main()
