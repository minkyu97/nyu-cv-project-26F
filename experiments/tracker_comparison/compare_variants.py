"""Side-by-side comparison of full-run variants (descriptive only; no new selection).

  A  results/full/                 float32 batch-1 detections, no extra NMS (the committed run)
  B  results/full_nms040/          the same detections + class-agnostic NMS 0.40 before tracking (#11's NMS)
  C  results/full_fp16b8_nms040/   fp16 batch-8 detections (#11's detection settings) + NMS 0.40

Per variant and tracker, with the README's aggregation rules (the same functions as summarize_full.py):
  macro IDF1        mean over S01-S05 of the per-scenario camera means
  pooled IDF1       from IDTP/IDFP/IDFN recovered per camera (stops on any recovery mismatch)
  mean recall       macro mean of motmetrics recall (CLEAR recall of the GT-masked evaluation)
  sum switches      over all 59 cameras
  mean IDs/GT       macro mean of pred_ids_per_gt_track
plus the macro ranking of each variant and the paired-bootstrap CI (2000 resamples, seed of summarize_full.py) of
TrackTrack - BoT-SORT in each variant.

Output: cache/variants/abc_comparison.csv and .json (local, Git-ignored), and a console table.
Usage:  uv run --locked python compare_variants.py
"""

import csv
import json
import os

import numpy as np

import summarize_full as sf

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = {"A": "results/full", "B": "results/full_nms040", "C": "results/full_fp16b8_nms040"}
OUT = os.path.join(HERE, "cache", "variants")
PAIR = ("tracktrack", "botsort")


def load_variant(rel):
    """-> per-camera rows (one per camera x tracker) for a complete variant; stops if any camera is missing."""
    sf.FULL_DIR = os.path.join(HERE, rel)
    rows, missing = [], []
    for scene in sf.SCENES:
        for cam in sf.expected_cameras(scene):
            runs, n = sf.load_camera(scene, cam)
            if runs is None:
                missing.append(f"{scene}/{cam}")
                continue
            gt = sf.load_gt_file(os.path.join(sf.DATASET, sf.SPLIT[scene], scene, cam, "gt", "gt.txt"))
            gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= n)]
            for t in sf.REQUIRED_TRACKERS:
                r = runs[t]
                tp, fp, fn = sf.recover_counts(scene, cam, t, r, len(gt), len(np.unique(gt[:, 1])))
                rows.append(dict(scene=scene, camera=cam, tracker=t, idf1=r["idf1"], recall=r["recall"],
                                 sw=r["num_switches"], ids=r["pred_ids_per_gt_track"], idtp=tp, idfp=fp, idfn=fn))
    if missing:
        raise SystemExit(f"ERROR: {rel} is incomplete ({len(missing)} cameras missing, e.g. {missing[0]})")
    return rows


def macro(rows, t, key):
    return float(np.mean([np.mean([r[key] for r in rows if r["tracker"] == t and r["scene"] == s]) for s in sf.SCENES]))


def summarize(rows):
    out = {}
    for t in sf.REQUIRED_TRACKERS:
        rs = [r for r in rows if r["tracker"] == t]
        out[t] = dict(macro_idf1=macro(rows, t, "idf1"), pooled_idf1=sf.pooled(rs), mean_recall=macro(rows, t, "recall"),
                      sum_switches=int(sum(r["sw"] for r in rs)), mean_ids_per_gt=macro(rows, t, "ids"))
    per_scene = {s: np.array([[next(r["idf1"] for r in rows if r["scene"] == s and r["camera"] == c and r["tracker"] == t)
                               for t in sf.REQUIRED_TRACKERS]
                              for c in sorted({r["camera"] for r in rows if r["scene"] == s})]) for s in sf.SCENES}
    boot = sf.bootstrap(per_scene, sf.REQUIRED_TRACKERS)
    i, j = (sf.REQUIRED_TRACKERS.index(k) for k in PAIR)
    pair = dict(diff=out[PAIR[0]]["macro_idf1"] - out[PAIR[1]]["macro_idf1"], ci95=sf.ci(boot[:, i] - boot[:, j]))
    return out, pair


def main():
    res = {}
    for v, rel in VARIANTS.items():
        rows = load_variant(rel)
        trackers, pair = summarize(rows)
        res[v] = dict(results_dir=rel, n_cameras=len(rows) // len(sf.REQUIRED_TRACKERS), trackers=trackers,
                      macro_ranking=sorted(trackers, key=lambda t: -trackers[t]["macro_idf1"]),
                      pooled_ranking=sorted(trackers, key=lambda t: -trackers[t]["pooled_idf1"]),
                      tracktrack_minus_botsort=pair)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "abc_comparison.json"), "w") as f:
        json.dump(dict(bootstrap=dict(n_resamples=sf.N_BOOT, seed=sf.SEED), variants=res), f, indent=2)
    keys = ["macro_idf1", "pooled_idf1", "mean_recall", "sum_switches", "mean_ids_per_gt"]
    with open(os.path.join(OUT, "abc_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tracker"] + [f"{k}_{v}" for k in keys for v in VARIANTS])
        for t in sf.REQUIRED_TRACKERS:
            w.writerow([t] + [round(res[v]["trackers"][t][k], 6) for k in keys for v in VARIANTS])

    print(f"{'tracker':10s} | {'macro IDF1 A/B/C':^26s} | {'pooled IDF1 A/B/C':^26s} | {'mean recall A/B/C':^26s} | "
          f"{'sum sw A/B/C':^15s} | {'IDs/GT A/B/C':^20s}")
    for t in sf.REQUIRED_TRACKERS:
        g = lambda k, fmt: " ".join(format(res[v]["trackers"][t][k], fmt) for v in VARIANTS)
        print(f"{t:10s} | {g('macro_idf1', '.4f'):26s} | {g('pooled_idf1', '.4f'):26s} | {g('mean_recall', '.4f'):26s} | "
              f"{g('sum_switches', '4d'):15s} | {g('mean_ids_per_gt', '.3f'):20s}")
    for v in VARIANTS:
        p = res[v]["tracktrack_minus_botsort"]
        print(f"\n{v}: macro  {' > '.join(res[v]['macro_ranking'])}\n   pooled {' > '.join(res[v]['pooled_ranking'])}"
              f"\n   TrackTrack - BoT-SORT macro {p['diff']:+.4f}  CI95 [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")
    print(f"\nwrote {os.path.relpath(OUT, HERE)}/abc_comparison.csv, .json")


if __name__ == "__main__":
    main()
