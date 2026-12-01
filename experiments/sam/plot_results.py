"""Report figures (results/figures/) from the result JSON of Tests 1-4.

  .venv/bin/python plot_results.py

The vehicles-per-frame figure also needs the tracks of Test 1 in cache/tracks/; the per-frame counts derived from them are
stored in results/objects_per_frame_S02_c009.json, which is used when the tracks are not available.

Colours follow the method throughout: YOLO26x + ByteTrack blue, SAM3.1 (32 objects) orange, SAM3.1 (16 objects) aqua,
SAM3 yellow; neutral grey for references (GT, variants without linking).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import CACHE, OUT, load_gt  # noqa: E402

SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"
YOLO, SAM31, SAM31_16, SAM3 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # validated categorical slots 1-4
GOOD, SERIOUS, CRITICAL = "#0ca30c", "#ec835a", "#d03b3b"  # status colours (always with a text label)
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def load(name):
    return json.load(open(os.path.join(OUT, name)))


def tidy(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170)
    plt.close(fig)
    print("saved", os.path.join(FIG, name))


def label_bars(ax, bars, fmt="{:.2f}"):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK2)


# ── Test 1 runs ─────────────────────────────────────────────────────────────────────────────────────────────────
runs = {}
for p in glob.glob(os.path.join(OUT, "sam_clip_sam3*_S02_c009_1_*.json")):
    r = json.load(open(p))
    key = f"{r['version']}_" + (f"obj{r['max_obj']}_b{r['batch']}" if r["version"] == "sam3.1" else "default")
    runs.setdefault(key, []).append(r)
longest = {k: max(v, key=lambda r: r["end"]) for k, v in runs.items()}
yolo = load("yolo_clip_yolo26x_640_bytetrack_S02_c009_1_1110.json")
NAMES = {"sam3_default": "SAM3 (3.0)", "sam3.1_obj16_b4": "SAM3.1, 16 objects (default)", "sam3.1_obj32_b2": "SAM3.1, 32 objects",
         "yolo": "YOLO26x + ByteTrack"}
COLORS = {"sam3_default": SAM3, "sam3.1_obj16_b4": SAM31_16, "sam3.1_obj32_b2": SAM31, "yolo": YOLO}

# GPU memory per frame
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for key in ("sam3_default", "sam3.1_obj16_b4", "sam3.1_obj32_b2"):
    r = longest[key]
    v = r["vram_per_frame_gib"]
    lab = f"{NAMES[key]}: peak {r['peak_vram_alloc_gib']:.1f} GiB"
    if r.get("oom_after_frames") is not None:
        lab += f", out of memory after frame {r['oom_after_frames']}"
    ax.plot(range(1, len(v) + 1), v, color=COLORS[key], lw=2, label=lab)
    if r.get("oom_after_frames") is not None:
        ax.plot([len(v)], [v[-1]], marker="X", ms=9, color=COLORS[key], mec=SURF, mew=1.5)
cap = 0.85 * 23.9
ax.axhline(cap, color=INK2, lw=1, ls=":")
ax.text(4, cap + 0.3, "process cap (85 % of 23.9 GiB)", fontsize=7, color=INK2)
ax.set_xlim(0, 330)
ax.set_xlabel("frame of the clip (S02 c009, prompt \"car\")")
ax.set_ylabel("allocated GPU memory (GiB)")
tidy(ax, "both")
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
save(fig, "clip_vram.png")

# Vehicles in view vs objects tracked (object cap)
counts_path = os.path.join(OUT, "objects_per_frame_S02_c009.json")
tpaths = {"sam3.1_obj16_b4": "sam3.1_obj16_b4_S02_c009_1_300", "sam3.1_obj32_b2": "sam3.1_obj32_b2_S02_c009_1_300",
          "yolo": "yolo26x_640_bytetrack_S02_c009_1_1110"}
if all(os.path.exists(os.path.join(CACHE, "tracks", v + ".npy")) for v in tpaths.values()):
    frames = np.arange(1, 301)
    counts = {}
    for k, v in tpaths.items():
        t = np.load(os.path.join(CACHE, "tracks", v + ".npy"))
        counts[k] = [int(len(np.unique(t[t[:, 0] == f, 1]))) for f in frames]
    gt = load_gt("S02", "c009")
    counts["gt"] = [int((gt[:, 0] == f).sum()) for f in frames]
    json.dump(dict(note="objects with a box in each frame 1-300 of S02 c009 (Test 1 tracks); gt = annotated vehicles, "
                        "which exclude vehicles seen by one camera only (e.g. parked)", counts=counts), open(counts_path, "w"), indent=1)
counts = json.load(open(counts_path))["counts"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(1, 301)
ax.plot(x, counts["yolo"], color=YOLO, lw=1.6, label="YOLO26x + ByteTrack: tracks with a box")
ax.plot(x, counts["sam3.1_obj32_b2"], color=SAM31, lw=2, label="SAM3.1, 32 objects: objects with a mask")
ax.plot(x, counts["sam3.1_obj16_b4"], color=SAM31_16, lw=2, label="SAM3.1, 16 objects (default): objects with a mask")
ax.plot(x, counts["gt"], color=NEUTRAL, lw=1.4, ls="--", label="GT vehicles (multi-camera vehicles only)")
for c in (16, 32):
    ax.axhline(c, color=INK2, lw=0.8, ls=":")
    ax.text(302, c, f"cap {c}", fontsize=7, color=INK2, va="center")
ax.set_xlim(0, 318)
ax.set_ylim(0, 35)
ax.set_xlabel("frame (S02 c009)")
ax.set_ylabel("vehicles / objects in the frame")
tidy(ax, "both")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.tight_layout()
save(fig, "clip_objects_per_frame.png")

# Accuracy (recall 1-90 vs 1-300) and speed
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
rows = []
for key in ("yolo", "sam3.1_obj32_b2", "sam3.1_obj16_b4", "sam3_default"):
    if key == "yolo":
        e90, e300, fps = yolo["eval"]["1-90"]["recall"], yolo["eval"]["1-300"]["recall"], yolo["fps_after_warmup"]
    else:
        r90 = next(r for r in runs[key] if "1-90" in r["eval"] and r.get("oom_after_frames") is None)
        e90 = r90["eval"]["1-90"]["largest_component_box"]["recall"]
        r300 = next((r for r in runs[key] if "1-300" in r["eval"] and r.get("oom_after_frames") is None), None)
        e300 = r300["eval"]["1-300"]["largest_component_box"]["recall"] if r300 else None
        fps = r90["fps"]
    rows.append((key, e90, e300, fps))
for key, e90, e300, _ in rows:
    c = COLORS[key]
    if e300 is not None:
        a1.plot([0, 1], [e90, e300], color=c, lw=2, marker="o", ms=7, mec=SURF, mew=1.5)
        a1.annotate(f"{NAMES[key]}  {e300:.3f}", (1, e300), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    else:
        oom = longest[key].get("oom_after_frames")
        a1.plot([0], [e90], color=c, marker="o", ms=7, mec=SURF, mew=1.5)
        a1.plot([0, 0.55], [e90, e90], color=c, lw=2, ls=(0, (2, 2)))
        a1.plot([0.55], [e90], marker="X", ms=9, color=c, mec=SURF, mew=1.5)
        a1.annotate(f"{NAMES[key]}: out of memory after frame {oom}", (0.55, e90), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7, color=INK)
a1.set_xticks([0, 1], ["frames 1–90\n(17 GT vehicles)", "frames 1–300\n(47 GT vehicles)"])
a1.set_xlim(-0.15, 2.1)
a1.set_ylim(0.55, 1.03)
a1.set_ylabel("recall (IoU ≥ 0.3, GT-masked)")
a1.set_title("Recall drops once the SAM3.1 object cap is reached", fontsize=9, loc="left")
tidy(a1)
order = rows[::-1]
y = np.arange(len(order))
bars = a2.barh(y, [r[3] for r in order], color=[COLORS[r[0]] for r in order], height=0.55)
for b, r in zip(bars, order):
    a2.annotate(f"{r[3]:.2f} fps" if r[3] < 10 else f"{r[3]:.0f} fps", (b.get_width(), b.get_y() + b.get_height() / 2),
                xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
a2.set_yticks(y, [NAMES[r[0]] for r in order], fontsize=8)
a2.set_xscale("log")
a2.set_xlim(0.3, 300)
a2.set_xlabel("frames per second (log scale)")
a2.set_title("Speed (SAM: propagation; YOLO: after warm-up)", fontsize=9, loc="left")
tidy(a2, "x")
fig.tight_layout()
save(fig, "clip_accuracy_speed.png")

# ── Test 2 ──────────────────────────────────────────────────────────────────────────────────────────────────────
ch = load("sam_chunks_S02_c009_1_1110.json")["methods"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
metrics = [("idf1", "IDF1"), ("idr", "IDR"), ("idp", "IDP"), ("recall", "recall")]
meths = [("sam3.1_chunks_naive", "SAM3.1 chunks, new IDs per chunk", NEUTRAL), ("sam3.1_chunks_iou_stitch", "SAM3.1 chunks, linked by IoU", SAM31),
         ("yolo26x_bytetrack_whole_video", "YOLO26x + ByteTrack, whole video", YOLO)]
w = 0.26
for i, (k, lab, c) in enumerate(meths):
    xs = np.arange(len(metrics)) + (i - 1) * w
    label_bars(ax, ax.bar(xs, [ch[k][m] for m, _ in metrics], width=w - 0.03, color=c, label=lab))
ax.set_xticks(np.arange(len(metrics)), [n for _, n in metrics])
ax.set_ylim(0, 1.1)
ax.set_ylabel("score (frames 1–1110, S02 c009)")
tidy(ax)
ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
save(fig, "chunks_metrics.png")

# ── Test 3 ──────────────────────────────────────────────────────────────────────────────────────────────────────
gs = load("gallery_search_S05_19cams_300.json")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1, 1.05]))
metrics = [("R1", "R1"), ("R5", "R5"), ("camera_recall_at_10", "camera\nrecall@10"), ("coverage", "coverage")]
for i, (k, lab, c) in enumerate([("A_yolo", "A: YOLO26x + ByteTrack gallery", YOLO), ("D_sam", "D: SAM3.1 gallery", SAM31)]):
    xs = np.arange(len(metrics)) + (i - 0.5) * 0.36
    label_bars(a1, a1.bar(xs, [gs["galleries"][k][m] for m, _ in metrics], width=0.33, color=c, label=lab))
a1.set_xticks(np.arange(len(metrics)), [n for _, n in metrics])
a1.set_ylim(0, 1.12)
a1.set_ylabel(f"share of {gs['queries']} queries")
a1.set_title("Photo search, S05, 19 cameras × 300 frames", fontsize=9, loc="left")
tidy(a1)
a1.legend(frameon=False, fontsize=7, loc="upper left")
pc = gs["sam"]["per_camera"]
cams = list(pc)
status = ["error" if pc[c].get("error") else "oom" if pc[c].get("oom_after_frames") is not None else "ok" for c in cams]
col = {"ok": GOOD, "oom": SERIOUS, "error": CRITICAL}
lab = {"ok": "completed 300 frames", "oom": "out of GPU memory", "error": "internal sam3 error"}
y = np.arange(len(cams))[::-1]
for st in ("ok", "oom", "error"):
    idx = [i for i, s in enumerate(status) if s == st]
    a2.barh(y[idx], [pc[cams[i]]["frames"] for i in idx], color=col[st], height=0.68, label=lab[st])
for i, c in enumerate(cams):
    if status[i] != "ok":
        a2.annotate(str(pc[c]["frames"]), (pc[c]["frames"], y[i]), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
a2.set_yticks(y, cams, fontsize=7)
a2.set_xlim(0, 330)
a2.axvline(300, color=INK2, lw=0.8, ls=":")
a2.set_xlabel("frames tracked by SAM3.1 (of 300)")
a2.set_title("SAM3.1 per camera (32 objects, one process per camera)", fontsize=9, loc="left")
tidy(a2, "x")
a2.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
fig.tight_layout()
save(fig, "gallery_search.png")

# ── Test 4 ──────────────────────────────────────────────────────────────────────────────────────────────────────
sm = load("sighting_mask_S02_c009.json")
SHOW = {106: ("#52514e", "vehicle 106 (32 px wide)"), 98: ("#9a9993", "vehicle 98 (66 px wide)")}  # two of the five correct ones
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for v in sm["vehicles"]:
    big = v["median_box_wh"][0] > 120
    if not big and v["gt_id"] not in SHOW:
        continue
    pf = v["per_frame"]
    c, lw, z = (SAM31, 2, 3) if big else (SHOW[v["gt_id"]][0], 1.4, 2)
    name = f"vehicle {v['gt_id']} ({v['median_box_wh'][0]:.0f} px wide, mask shrinks)" if big else SHOW[v["gt_id"]][1]
    xs = [p["frame"] - v["frames"][0] for p in pf]
    ys = [p["mask_vs_yolo"] if p["mask_vs_yolo"] is not None else np.nan for p in pf]
    a1.plot(xs, ys, color=c, lw=lw, zorder=z, label=name)
    gx = [p["frame"] - v["frames"][0] for p in pf if p["mask_vs_gt"] is not None]
    gy = [p["mask_vs_gt"] for p in pf if p["mask_vs_gt"] is not None]
    a2.plot(gx, gy, color=c, lw=lw, zorder=z)
    if not big:  # direct labels at the line ends (right panel; the left panel has the legend)
        a2.annotate(f"{v['gt_id']}", (gx[-1], gy[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
a1.axhline(0.5, color=INK2, lw=0.9, ls="--")
a1.text(150, 0.52, "possible alert level 0.5", fontsize=7, color=INK2)
a1.set_xlabel("frames after the prompt")
a1.set_ylabel("IoU")
a1.set_title("Check available in the demo: mask box vs YOLO tracklet box", fontsize=9, loc="left")
a1.set_ylim(0, 1.02)
tidy(a1, "both")
a1.legend(frameon=False, fontsize=7, loc="lower left")
a2.axhline(0.5, color=INK2, lw=0.9, ls=":")
a2.text(70, 0.52, "≈ a tight box against the padded GT box", fontsize=7, color=INK2)
a2.set_xlabel("frames after the prompt (frames with a GT box)")
a2.set_title("Validation against GT: mask box vs GT box", fontsize=9, loc="left")
tidy(a2, "both")
fig.tight_layout()
save(fig, "sighting_mask_iou.png")

# ── Cost of the whole dataset ───────────────────────────────────────────────────────────────────────────────────
FR = 129000  # ≈ 3.58 h at 10 fps
LOAD_S = 18.0  # model loading + first prompt per chunk (Test 2)
# SAM3.1 propagation speed (prompt time excluded, it is part of LOAD_S): pooled over the runs of Test 3, unfinished runs
# included, and Test 1
_pc = list(gs["sam"]["per_camera"].values())
SAM31_FPS = (sum(v["frames"] for v in _pc) / sum(v["frames"] / v["fps"] for v in _pc),
             load("sam_clip_sam3.1_obj32_b2_S02_c009_1_300.json")["fps"])


def sam31_hours(chunk, overlap=30):
    stride = chunk - overlap
    return tuple(FR * chunk / stride / f / 3600 + FR / stride * LOAD_S / 3600 for f in SAM31_FPS)


print("SAM3.1 fps", [round(f, 2) for f in SAM31_FPS], "| hours, 300-frame chunks", [round(h, 1) for h in sam31_hours(300)],
      "| 128-frame chunks", [round(h, 1) for h in sam31_hours(128)], "| loading", [round(FR / (c - 30) * LOAD_S / 3600, 1) for c in (300, 128)])
rows = [("YOLO26x + ByteTrack", YOLO, (FR / 78 / 3600, FR / 66 / 3600)),
        ("SAM3.1, 300-frame chunks", SAM31, sam31_hours(300)),
        ("SAM3.1, 128-frame chunks\n(no out-of-memory in Test 3)", SAM31, sam31_hours(128)),
        ("SAM3 (3.0), propagation only", SAM3, (FR / 0.61 / 3600, FR / 0.53 / 3600))]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
y = np.arange(len(rows))[::-1]
for yi, (lab, c, (lo, hi)) in zip(y, rows):
    mean = (lo + hi) / 2  # mean of the range given in the table
    ax.barh(yi, mean, color=c, height=0.55)
    ax.annotate(f"{mean:.1f} h" if mean >= 1 else f"{mean * 60:.0f} min", (mean, yi), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=7, color=INK)
ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
ax.set_xlim(0, 75)
ax.set_xlabel("hours for all ≈129,000 CityFlowV2 frames (mean of the estimated range)")
tidy(ax, "x")
fig.tight_layout()
save(fig, "dataset_cost.png")
