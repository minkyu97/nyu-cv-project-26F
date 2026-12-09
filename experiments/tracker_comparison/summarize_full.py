"""Summarize the full-length run (run_full.sh) by the README's "Selection rule (full run)".

Input : <results-dir>/<S>/<cam>_results.json (all cameras of S01-S05; default results/full) and each camera's gt.txt.
Output: summary.csv, selection.json, figures/macro_idf1_ci.png
        -> <results-dir>/                   only when every camera of S01-S05 is complete
        -> cache/<name of results-dir>/preview/  otherwise (the missing cameras are listed), or with --preview
        Existing final outputs are never replaced without --overwrite (results/full/ holds committed ones).

Per camera and tracker, IDTP/IDFP/IDFN are recovered from the stored idr/idp and
n_gt = number of GT rows with 1 <= frame <= n_frames (= IDTP + IDFN):
    IDTP = round(idr * n_gt), IDFN = n_gt - IDTP, IDFP = round(IDTP / idp - IDTP)
The script stops if IDTP = 0, if the recovered counts are not integers, or if the IDF1
recomputed from them differs from the stored idf1.

Selection: primary = macro mean IDF1 (unweighted mean of the scenario means, each the
unweighted mean over its cameras). Secondary = pooled IDF1 over all cameras (reported only).
Tie: paired bootstrap over cameras within each scenario (2000 resamples, seed SEED); if the
95% percentile CI of the macro difference between the top two includes 0, the tie is broken
by lower macro mean IDs/GT, then fewer total ID switches, then lower macro mean ms/frame.

Usage:
  uv run --locked python summarize_full.py            # final if complete, else preview
  uv run --locked python summarize_full.py --preview  # always preview
  uv run --locked python summarize_full.py --results-dir results/full_nms040 --descriptive   # a variant

--descriptive: for runs on which no selection was made (the NMS 0.40 variants B and C, README Section 11.6).
selection.json then has "status": "descriptive", "selected": null and "decided_by": null, with a note; all
numbers (rankings, differences, CIs, tie flag, per-tracker values) are computed as before.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from track import DATASET, REQUIRED_TRACKERS, git_state, load_gt_file

HERE = os.path.dirname(os.path.abspath(__file__))
FULL_DIR = os.path.join(HERE, "results", "full")
PREVIEW_DIR = os.path.join(HERE, "cache", "full", "preview")
SCENES = ["S01", "S02", "S03", "S04", "S05"]
SPLIT = {"S01": "train", "S02": "validation", "S03": "train", "S04": "train", "S05": "validation"}
N_BOOT = 2000
SEED = 20261202
IDF1_TOL = 1e-9   # stored vs recomputed IDF1
INT_TOL = 1e-6    # recovered counts must be integers within this


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def expected_cameras(scene):
    d = os.path.join(DATASET, SPLIT[scene], scene)
    cams = sorted(c for c in os.listdir(d) if c.startswith("c") and os.path.isdir(os.path.join(d, c)))
    if not cams:
        fail(f"no cameras under {d}")
    return cams


def load_camera(scene, cam):
    """Return (runs by tracker, n_frames) if the camera is complete, else (None, reason)."""
    path = os.path.join(FULL_DIR, scene, f"{cam}_results.json")
    if not os.path.exists(path):
        return None, "no result file"
    r = json.load(open(path))
    info = r.get("run_info")
    if not info:
        return None, "no run_info (tracking still running or interrupted)"
    n = info["detection"]["frames_processed"]
    runs = {x["tracker"]: x for x in r["runs"] if x["n_frames"] == n}
    missing = [t for t in REQUIRED_TRACKERS if t not in runs]
    if missing:
        return None, f"trackers missing at {n} frames: {' '.join(missing)}"
    return runs, n


def recover_counts(scene, cam, tracker, run, n_gt, n_gt_ids):
    where = f"{scene}/{cam}/{tracker}"
    if run["gt_tracks"] != n_gt_ids:
        fail(f"{where}: stored gt_tracks {run['gt_tracks']} != {n_gt_ids} GT ids in frames 1..{run['n_frames']}")
    idtp_f = run["idr"] * n_gt
    idtp = int(round(idtp_f))
    if idtp == 0:
        fail(f"{where}: IDTP = 0 (idr={run['idr']}, idp={run['idp']}); IDFP cannot be recovered")
    if abs(idtp_f - idtp) > INT_TOL:
        fail(f"{where}: idr*n_gt = {idtp_f!r} is not an integer; n_gt={n_gt} does not match the evaluation")
    idfp_f = idtp / run["idp"] - idtp
    idfp = int(round(idfp_f))
    if abs(idfp_f - idfp) > INT_TOL:
        fail(f"{where}: IDTP/idp - IDTP = {idfp_f!r} is not an integer")
    idfn = n_gt - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn)
    if abs(idf1 - run["idf1"]) > IDF1_TOL:
        fail(f"{where}: recovered IDF1 {idf1!r} != stored idf1 {run['idf1']!r}")
    return idtp, idfp, idfn


def pooled(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("idtp", "idfp", "idfn"))
    return 2 * tp / (2 * tp + fp + fn)


def bootstrap(per_scene, trackers):
    """Paired bootstrap of the macro mean IDF1: cameras resampled within each scenario, the same
    draw for every tracker. per_scene: {scene: array (n_cams, n_trackers)}. Returns (N_BOOT, n_trackers)."""
    rng = np.random.default_rng(SEED)
    scene_means = []
    for scene in sorted(per_scene):
        m = per_scene[scene]
        idx = rng.integers(0, len(m), size=(N_BOOT, len(m)))
        scene_means.append(m[idx].mean(axis=1))          # (N_BOOT, n_trackers)
    return np.mean(scene_means, axis=0)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def plot(selection, path, preview_note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, dot = "#191919", "#666666", "#e5e5e5", "#257de0"
    order = selection["macro_ranking"]                 # best at the top
    t = selection["trackers"]
    vals = np.array([t[k]["macro_idf1"] for k in order])
    los = np.array([t[k]["macro_idf1_ci95"][0] for k in order])
    his = np.array([t[k]["macro_idf1_ci95"][1] for k in order])

    # Dot-and-whisker on a zoomed axis: the x range covers only the CIs (plus room for labels),
    # so differences of a few thousandths are visible. Not a bar chart, so no zero baseline is implied.
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
    y = np.arange(len(order))[::-1]
    ax.hlines(y, los, his, color=dot, linewidth=2, zorder=2)
    ax.plot(vals, y, "o", ms=8, color=dot, markeredgecolor="white", markeredgewidth=2, zorder=3)
    span = his.max() - los.min()
    for yi, k, v, lo, hi in zip(y, order, vals, los, his):
        ax.text(hi + 0.03 * span, yi, f"{v:.4f}  [{lo:.4f}, {hi:.4f}]", va="center", fontsize=8, color=ink)
    names = [f"{k} (selected)" if k == selection["selected"] else k for k in order]
    ax.set_yticks(y, names, color=ink, fontsize=9)
    ax.set_xlim(los.min() - 0.05 * span, his.max() + 0.55 * span)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Macro mean IDF1 (zoomed axis, does not start at 0)", color=ink2, fontsize=8.5)
    ax.xaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.tick_params(colors=ink2, length=0)
    title = "Macro mean IDF1 per tracker, 95% paired-bootstrap CI"
    fig.text(0.02, 0.965, title, color=ink, fontsize=11, va="top")
    sub = (f"Mean of scenario means over {', '.join(selection['scenes_used'])}; "
           f"{selection['n_cameras_used']} cameras, {N_BOOT} resamples, seed {SEED}")
    if preview_note:
        sub = "PREVIEW (incomplete run): " + sub
    fig.text(0.02, 0.905, sub, fontsize=7.5, color=ink2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)


def main():
    global FULL_DIR, PREVIEW_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="write to the preview directory even if complete")
    ap.add_argument("--results-dir", default=FULL_DIR, help="directory of <S>/<cam>_results.json (default results/full)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing final outputs in --results-dir")
    ap.add_argument("--descriptive", action="store_true",
                    help='no selection is made on this run: status "descriptive", selected and decided_by null')
    args = ap.parse_args()
    FULL_DIR = os.path.abspath(args.results_dir)
    if os.path.dirname(FULL_DIR) != os.path.join(HERE, "results"):
        fail(f"--results-dir must be a directory directly under results/, got {FULL_DIR}")
    PREVIEW_DIR = os.path.join(HERE, "cache", os.path.basename(FULL_DIR), "preview")

    # ── collect complete cameras, list the missing ones ────────────────────
    rows, missing = [], []
    for scene in SCENES:
        for cam in expected_cameras(scene):
            runs, n = load_camera(scene, cam)
            if runs is None:
                missing.append((scene, cam, n))
                continue
            gt = load_gt_file(os.path.join(DATASET, SPLIT[scene], scene, cam, "gt", "gt.txt"))
            gt = gt[(gt[:, 0] >= 1) & (gt[:, 0] <= n)]
            n_gt, n_gt_ids = len(gt), len(np.unique(gt[:, 1]))
            for tracker in REQUIRED_TRACKERS:
                run = runs[tracker]
                idtp, idfp, idfn = recover_counts(scene, cam, tracker, run, n_gt, n_gt_ids)
                rows.append(dict(scene=scene, camera=cam, tracker=tracker, n_frames=n, n_gt=n_gt,
                                 idf1=run["idf1"], num_switches=run["num_switches"],
                                 ids_per_gt=run["pred_ids_per_gt_track"],
                                 ms_per_frame=run["ms_per_frame_this_machine"],
                                 idtp=idtp, idfp=idfp, idfn=idfn))

    preview = args.preview or bool(missing)
    out_dir = PREVIEW_DIR if preview else FULL_DIR
    finals = [os.path.join(out_dir, f) for f in ("summary.csv", "selection.json", "figures/macro_idf1_ci.png")]
    if not preview and not args.overwrite and any(os.path.exists(f) for f in finals):
        fail(f"final outputs already exist in {os.path.relpath(out_dir, HERE)}/; pass --overwrite to replace them")
    if missing:
        print(f"{len(missing)} camera(s) not finished -> preview mode, writing to {os.path.relpath(out_dir, HERE)}/")
        for scene, cam, why in missing:
            print(f"  missing {scene}/{cam}: {why}")
    if not rows:
        fail("no finished camera yet; nothing to summarize")

    # ── per scenario x tracker ────────────────────────────────────────────
    scenes_used = [s for s in SCENES if any(r["scene"] == s for r in rows)]
    table = []
    for scene in scenes_used:
        for tracker in REQUIRED_TRACKERS:
            rs = [r for r in rows if r["scene"] == scene and r["tracker"] == tracker]
            table.append(dict(scene=scene, tracker=tracker, num_cameras=len(rs),
                              cameras=" ".join(r["camera"] for r in rs),
                              mean_idf1=np.mean([r["idf1"] for r in rs]),
                              sum_switches=int(sum(r["num_switches"] for r in rs)),
                              mean_ids_per_gt=np.mean([r["ids_per_gt"] for r in rs]),
                              mean_ms_per_frame=np.mean([r["ms_per_frame"] for r in rs]),
                              pooled_idf1=pooled(rs),
                              idtp=sum(r["idtp"] for r in rs), idfp=sum(r["idfp"] for r in rs),
                              idfn=sum(r["idfn"] for r in rs)))

    # ── across scenarios: macro (mean of scenario means), pooled, totals ───
    tr = {}
    for tracker in REQUIRED_TRACKERS:
        ts = [t for t in table if t["tracker"] == tracker]
        rs = [r for r in rows if r["tracker"] == tracker]
        tr[tracker] = dict(macro_idf1=float(np.mean([t["mean_idf1"] for t in ts])),
                           pooled_idf1=float(pooled(rs)),
                           macro_ids_per_gt=float(np.mean([t["mean_ids_per_gt"] for t in ts])),
                           total_switches=int(sum(t["sum_switches"] for t in ts)),
                           macro_ms_per_frame=float(np.mean([t["mean_ms_per_frame"] for t in ts])),
                           idtp=int(sum(r["idtp"] for r in rs)), idfp=int(sum(r["idfp"] for r in rs)),
                           idfn=int(sum(r["idfn"] for r in rs)))
        table.append(dict(scene="ALL", tracker=tracker, num_cameras=len(rs), cameras="",
                          mean_idf1=tr[tracker]["macro_idf1"], sum_switches=tr[tracker]["total_switches"],
                          mean_ids_per_gt=tr[tracker]["macro_ids_per_gt"],
                          mean_ms_per_frame=tr[tracker]["macro_ms_per_frame"],
                          pooled_idf1=tr[tracker]["pooled_idf1"],
                          idtp=tr[tracker]["idtp"], idfp=tr[tracker]["idfp"], idfn=tr[tracker]["idfn"]))

    # ── bootstrap ─────────────────────────────────────────────────────────
    per_scene = {}
    for scene in scenes_used:
        cams = sorted({r["camera"] for r in rows if r["scene"] == scene})
        idx = {(r["camera"], r["tracker"]): r["idf1"] for r in rows if r["scene"] == scene}
        per_scene[scene] = np.array([[idx[(c, t)] for t in REQUIRED_TRACKERS] for c in cams])
    boot = bootstrap(per_scene, REQUIRED_TRACKERS)
    for j, tracker in enumerate(REQUIRED_TRACKERS):
        tr[tracker]["macro_idf1_ci95"] = ci(boot[:, j])

    macro_rank = sorted(REQUIRED_TRACKERS, key=lambda t: -tr[t]["macro_idf1"])
    pooled_rank = sorted(REQUIRED_TRACKERS, key=lambda t: -tr[t]["pooled_idf1"])
    a, b = macro_rank[0], macro_rank[1]
    diff = boot[:, REQUIRED_TRACKERS.index(a)] - boot[:, REQUIRED_TRACKERS.index(b)]
    diff_ci = ci(diff)
    tie = diff_ci[0] <= 0 <= diff_ci[1]
    j0 = REQUIRED_TRACKERS.index(a)
    vs_first = {k: {"diff": float(tr[a]["macro_idf1"] - tr[k]["macro_idf1"]),
                    "ci95": ci(boot[:, j0] - boot[:, REQUIRED_TRACKERS.index(k)])} for k in macro_rank[1:]}
    decided_by, selected = "macro_idf1", a
    if tie:
        decided_by, selected = "unresolved (identical on all tie-break keys)", None
        for key, better in (("macro_ids_per_gt", min), ("total_switches", min), ("macro_ms_per_frame", min)):
            if tr[a][key] != tr[b][key]:
                decided_by, selected = key, better((a, b), key=lambda t: tr[t][key])
                break

    selection = {
        "status": "preview" if preview else "final",
        "rule": "README.md, section 'Selection rule (full run)'",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": git_state(),
        "scenes_used": scenes_used,
        "scenes_missing_entirely": [s for s in SCENES if s not in scenes_used],
        "n_cameras_used": len({(r["scene"], r["camera"]) for r in rows}),
        "missing_cameras": [f"{s}/{c}" for s, c, _ in missing],
        "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "ci": "95% percentile",
                      "resampling": "cameras with replacement within each scenario, paired across trackers"},
        "macro_ranking": macro_rank,
        "pooled_ranking": pooled_rank,
        "top_two": [a, b],
        "macro_diff_top_two": float(tr[a]["macro_idf1"] - tr[b]["macro_idf1"]),
        "macro_diff_top_two_ci95": diff_ci,
        "macro_diff_first_vs_others": vs_first,
        "tie": bool(tie),
        "decided_by": decided_by,
        "selected": selected,
        "notes": ["ms/frame comes from a shared server and is noisy; it is only the last tie-break key",
                  "IDs/GT, ID switches and ms/frame use the same macro rule as IDF1 (mean of scenario "
                  "means), except switches, which are summed over all cameras"],
        "trackers": tr,
    }
    if args.descriptive and not preview:
        selection["status"] = "descriptive"
        selection["selected"] = None
        selection["decided_by"] = None
        selection["notes"].insert(0, "DESCRIPTIVE: no selection was made on this run. The selection rule (README "
                                     "Section 10) was applied to run A (results/full/) only; the rankings, "
                                     "differences and CIs here are reported for comparison (README Section 11.6)")
    if preview:
        selection["notes"].insert(0, "PREVIEW: computed on the finished cameras only; not a selection result")

    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    fields = ["scene", "tracker", "num_cameras", "mean_idf1", "pooled_idf1", "sum_switches",
              "mean_ids_per_gt", "mean_ms_per_frame", "idtp", "idfp", "idfn", "cameras"]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in table:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items()})
    with open(os.path.join(out_dir, "selection.json"), "w") as f:
        json.dump(selection, f, indent=2)
        f.write("\n")
    plot(selection, os.path.join(out_dir, "figures", "macro_idf1_ci.png"), preview)

    # ── console report ────────────────────────────────────────────────────
    print(f"\n{'scene':5s} {'tracker':10s} {'cams':>4s} {'meanIDF1':>8s} {'pooledIDF1':>10s} {'sw':>5s} "
          f"{'IDs/GT':>6s} {'ms/f':>5s}")
    for t in table:
        print(f"{t['scene']:5s} {t['tracker']:10s} {t['num_cameras']:4d} {t['mean_idf1']:8.4f} "
              f"{t['pooled_idf1']:10.4f} {t['sum_switches']:5d} {t['mean_ids_per_gt']:6.3f} "
              f"{t['mean_ms_per_frame']:5.2f}")
    print(f"\nmacro ranking : {' > '.join(macro_rank)}")
    print(f"pooled ranking: {' > '.join(pooled_rank)}")
    for k in macro_rank:
        print(f"  {k:10s} macro {tr[k]['macro_idf1']:.4f}  CI95 [{tr[k]['macro_idf1_ci95'][0]:.4f}, "
              f"{tr[k]['macro_idf1_ci95'][1]:.4f}]  pooled {tr[k]['pooled_idf1']:.4f}")
    for k, v in vs_first.items():
        print(f"  {a} - {k:10s} {v['diff']:+.4f}  CI95 [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print(f"top two {a} - {b}: {selection['macro_diff_top_two']:+.4f}  CI95 [{diff_ci[0]:+.4f}, {diff_ci[1]:+.4f}]"
          f"  -> {'TIE' if tie else 'no tie'}; "
          + ("no selection (descriptive)" if selection["status"] == "descriptive"
             else f"selected {selected} (decided by {decided_by})"))
    print(f"\n[{selection['status']}] wrote {os.path.relpath(out_dir, HERE)}/summary.csv, selection.json, "
          f"figures/macro_idf1_ci.png")


if __name__ == "__main__":
    main()
