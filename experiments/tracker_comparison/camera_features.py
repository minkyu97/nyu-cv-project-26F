"""Per-camera features vs tracker differences for the full run (descriptive only; 59 cameras).

Input : results/full/<S>/<cam>_results.json, the detection caches they name in run_info,
        and each camera's vdo.avi (frame size only).
Output: results/full/analysis/camera_features.csv   one row per camera: features + IDF1 per tracker
        results/full/analysis/correlations.csv      Spearman rho of each feature vs the IDF1 deltas
        results/full/analysis/winners.csv           cameras won per tracker
        results/full/analysis/pooled_gap_contributions.csv
                                                    leave-one-camera-out change of the pooled
                                                    TrackTrack - FastTrack IDF1 gap
        results/full/figures/dets_per_frame_vs_dIDF1_tracktrack_fasttrack.png

Features (per camera, over frames 1..n_frames, i.e. what the trackers saw):
  dets_per_frame          detection rows / n_frames (conf >= 0.1, car/bus/truck)
  median_box_area_frac    median of w*h / (frame width * frame height)
  overlap_rate            share of detections with IoU >= 0.3 to another detection in the same frame
  n_frames                video length (frames processed)
  gt_tracks               GT tracks in frames 1..n_frames (as stored by track.py)

The results are descriptive: no p-values are reported, and 59 cameras across 5 scenarios
are not independent samples.
"""

import csv
import glob
import json
import os

import cv2
import numpy as np
from scipy.stats import spearmanr

from summarize_full import recover_counts
from track import DATASET, REQUIRED_TRACKERS, iou_matrix, load_gt_file

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "results", "full")
OUT = os.path.join(FULL, "analysis")
FIG = os.path.join(FULL, "figures", "dets_per_frame_vs_dIDF1_tracktrack_fasttrack.png")
SPLIT = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation"}
FEATURES = ["dets_per_frame", "median_box_area_frac", "overlap_rate", "n_frames", "gt_tracks"]
DELTAS = {"dIDF1_tracktrack_fasttrack": ("tracktrack", "fasttrack"),
          "dIDF1_tracktrack_botsort": ("tracktrack", "botsort")}
IOU_THR = 0.3
POOL_PAIR = ("tracktrack", "fasttrack")


def pooled_gap(rows):
    """Pooled IDF1 of POOL_PAIR[0] minus POOL_PAIR[1] over the given cameras."""
    def pooled(t):
        tp, fp, fn = (sum(r[f"{k}_{t}"] for r in rows) for k in ("idtp", "idfp", "idfn"))
        return 2 * tp / (2 * tp + fp + fn)
    return pooled(POOL_PAIR[0]) - pooled(POOL_PAIR[1])


def gap_contributions(rows):
    """Per camera: gap(all) - gap(all but this camera), plus the n_gt-weighted delta, most negative first."""
    full, n_all = pooled_gap(rows), sum(r["n_gt"] for r in rows)
    out = []
    for i, r in enumerate(rows):
        d = r["dIDF1_tracktrack_fasttrack"]
        out.append(dict(scene=r["scene"], camera=r["camera"], n_gt=r["n_gt"],
                        n_gt_share=r["n_gt"] / n_all, dIDF1_tracktrack_fasttrack=d,
                        loo_contribution=full - pooled_gap(rows[:i] + rows[i + 1:]),
                        pooled_gap_without=pooled_gap(rows[:i] + rows[i + 1:]),
                        n_gt_weighted_delta=r["n_gt"] * d / n_all))
    return full, sorted(out, key=lambda c: c["loo_contribution"])


def overlap_rate(dets):
    """Share of detections whose IoU with another detection of the same frame is >= IOU_THR."""
    if not len(dets):
        return 0.0
    order = np.argsort(dets[:, 0], kind="stable")
    d = dets[order]
    starts = np.flatnonzero(np.r_[True, d[1:, 0] != d[:-1, 0]])
    ends = np.r_[starts[1:], len(d)]
    hit = 0
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        iou = iou_matrix(d[s:e, 1:5], d[s:e, 1:5])
        np.fill_diagonal(iou, 0)
        hit += int((iou.max(1) >= IOU_THR).sum())
    return hit / len(d)


def camera_row(path):
    scene = os.path.basename(os.path.dirname(path))
    cam = os.path.basename(path).split("_")[0]
    r = json.load(open(path))
    n = r["run_info"]["detection"]["frames_processed"]
    runs = {x["tracker"]: x for x in r["runs"] if x["n_frames"] == n}
    dets = np.load(os.path.join(HERE, r["run_info"]["detection"]["cache"]))
    dets = dets[dets[:, 0] <= n]
    cap = cv2.VideoCapture(os.path.join(DATASET, SPLIT[scene], scene, cam, "vdo.avi"))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not (w and h):
        raise SystemExit(f"ERROR: cannot read frame size of {scene}/{cam}")
    gt_tracks = {runs[t]["gt_tracks"] for t in REQUIRED_TRACKERS}
    assert len(gt_tracks) == 1, f"{scene}/{cam}: gt_tracks differ between trackers"
    row = dict(scene=scene, camera=cam, frame_w=int(w), frame_h=int(h), n_frames=n,
               dets_per_frame=len(dets) / n,
               median_box_area_frac=float(np.median(dets[:, 3] * dets[:, 4]) / (w * h)) if len(dets) else 0.0,
               overlap_rate=overlap_rate(dets), gt_tracks=gt_tracks.pop())
    for t in REQUIRED_TRACKERS:
        row[f"idf1_{t}"] = runs[t]["idf1"]
    gt = load_gt_file(os.path.join(DATASET, SPLIT[scene], scene, cam, "gt", "gt.txt"))
    gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= n)]
    row["n_gt"] = len(gt)
    for t in POOL_PAIR:
        row[f"idtp_{t}"], row[f"idfp_{t}"], row[f"idfn_{t}"] = recover_counts(
            scene, cam, t, runs[t], len(gt), len(np.unique(gt[:, 1])))
    for k, (a, b) in DELTAS.items():
        row[k] = runs[a]["idf1"] - runs[b]["idf1"]
    best = max(runs[t]["idf1"] for t in REQUIRED_TRACKERS)
    row["winner"] = "+".join(t for t in REQUIRED_TRACKERS if runs[t]["idf1"] == best)  # '+' joins exact ties
    return row


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    # one colour and one marker per scenario (colour is not the only cue: 5 hues on a scatter)
    style = {"S01": ("#257de0", "o"), "S02": ("#f47230", "s"), "S03": ("#00b894", "^"),
             "S04": ("#f2a600", "D"), "S05": ("#ee7fac", "v")}
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    ax.axhline(0, color=ink2, linewidth=1, zorder=1)
    for s, (c, m) in style.items():
        rs = [r for r in rows if r["scene"] == s]
        ax.scatter([r["dets_per_frame"] for r in rs], [r["dIDF1_tracktrack_fasttrack"] for r in rs],
                   s=48, c=c, marker=m, edgecolors="white", linewidths=1, label=f"{s} ({len(rs)})", zorder=3)
    for r in rows:
        if r["camera"] == "c029":
            ax.annotate(f"{r['scene']}/c029", (r["dets_per_frame"], r["dIDF1_tracktrack_fasttrack"]),
                        xytext=(6, -10 if r["dIDF1_tracktrack_fasttrack"] < 0 else 6),
                        textcoords="offset points", fontsize=8, color=ink)
    rho = spearmanr([r["dets_per_frame"] for r in rows], [r["dIDF1_tracktrack_fasttrack"] for r in rows])[0]
    ax.set_xlabel("Detections per frame (YOLO26x, conf ≥ 0.1)", color=ink2, fontsize=9)
    ax.set_ylabel("ΔIDF1 (TrackTrack − FastTrack)", color=ink2, fontsize=9)
    ax.grid(True, color=grid, linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(ink2)
    ax.tick_params(colors=ink2, length=0, labelsize=8)
    ax.legend(title="Scenario (cameras)", fontsize=8, title_fontsize=8, frameon=False, loc="upper right")
    fig.text(0.02, 0.965, "Per-camera IDF1 difference vs detection density", color=ink, fontsize=11, va="top")
    fig.text(0.02, 0.91, f"Full run, {len(rows)} cameras; above 0 = TrackTrack better. Spearman ρ = {rho:+.2f} "
             "(descriptive only)", color=ink2, fontsize=7.5, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG)
    plt.close(fig)


def main():
    paths = sorted(glob.glob(os.path.join(FULL, "S0[1-5]", "c*_results.json")))
    if len(paths) != 59:
        raise SystemExit(f"ERROR: expected 59 per-camera result files, found {len(paths)}")
    rows = [camera_row(p) for p in paths]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)

    with open(os.path.join(OUT, "camera_features.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    wins = {t: sum(r["winner"] == t for r in rows) for t in REQUIRED_TRACKERS}
    ties = sorted({r["winner"] for r in rows if "+" in r["winner"]})
    for t in ties:
        wins[t] = sum(r["winner"] == t for r in rows)
    with open(os.path.join(OUT, "winners.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["winner", "cameras", "by_scene"])
        for t, n in wins.items():
            by = {s: sum(r["winner"] == t and r["scene"] == s for r in rows) for s in SPLIT}
            w.writerow([t, n, " ".join(f"{s}:{k}" for s, k in by.items() if k)])

    corr = []
    for feat in FEATURES:
        x = [r[feat] for r in rows]
        for k in DELTAS:
            corr.append(dict(feature=feat, delta=k, spearman_rho=round(float(spearmanr(x, [r[k] for r in rows])[0]), 4),
                             n=len(rows)))
    with open(os.path.join(OUT, "correlations.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr[0]))
        w.writeheader()
        w.writerows(corr)
    plot(rows)
    gap, contrib = gap_contributions(rows)
    by_size = sorted(rows, key=lambda r: -r["n_gt"])
    for c in contrib:
        c["n_gt_rank"] = 1 + next(i for i, r in enumerate(by_size) if (r["scene"], r["camera"]) == (c["scene"], c["camera"]))
    with open(os.path.join(OUT, "pooled_gap_contributions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(contrib[0]))
        w.writeheader()
        w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()} for c in contrib)

    # console report
    print(f"{'scene/cam':10s} {'fr':>5s} {'det/f':>6s} {'area%':>6s} {'ovl':>5s} {'gt':>3s} "
          f"{'TT-FT':>7s} {'TT-BoT':>7s} winner")
    for r in rows:
        print(f"{r['scene']}/{r['camera']} {r['n_frames']:5d} {r['dets_per_frame']:6.2f} "
              f"{100 * r['median_box_area_frac']:6.3f} {r['overlap_rate']:5.3f} {r['gt_tracks']:3d} "
              f"{r['dIDF1_tracktrack_fasttrack']:+7.4f} {r['dIDF1_tracktrack_botsort']:+7.4f} {r['winner']}")
    print("\ncameras won (highest IDF1):", ", ".join(f"{t} {n}" for t, n in wins.items()))
    print("\nSpearman rho (n=59, descriptive):")
    print(f"  {'feature':22s} {'TT-FT':>7s} {'TT-BoT':>7s}")
    for feat in FEATURES:
        v = {c["delta"]: c["spearman_rho"] for c in corr if c["feature"] == feat}
        print(f"  {feat:22s} {v['dIDF1_tracktrack_fasttrack']:+7.3f} {v['dIDF1_tracktrack_botsort']:+7.3f}")
    print(f"\npooled IDF1 gap TrackTrack - FastTrack, all cameras: {gap:+.5f}")
    print(f"  {'camera':9s} {'n_gt':>6s} {'rank':>4s} {'share':>6s} {'dIDF1':>8s} {'LOO':>9s} {'gap w/o':>9s}")
    for c in contrib[:5] + [None] + contrib[-3:]:
        if c is None:
            print("  ... largest positive:")
            continue
        print(f"  {c['scene']}/{c['camera']} {c['n_gt']:6d} {c['n_gt_rank']:4d} {100 * c['n_gt_share']:5.1f}% "
              f"{c['dIDF1_tracktrack_fasttrack']:+8.4f} {c['loo_contribution']:+9.5f} {c['pooled_gap_without']:+9.5f}")
    rho_ngt = spearmanr([r["n_gt"] for r in rows], [r["dIDF1_tracktrack_fasttrack"] for r in rows])[0]
    print(f"  Spearman n_gt (GT boxes) vs dIDF1 TT-FT: {rho_ngt:+.3f}")
    print(f"\nwrote {os.path.relpath(OUT, HERE)}/{{camera_features,correlations,winners,pooled_gap_contributions}}.csv, "
          f"{os.path.relpath(FIG, HERE)}")


if __name__ == "__main__":
    main()
