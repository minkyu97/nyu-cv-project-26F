"""Test 5: text-prompted SAM3.1 segmentation tracking with attribute prompts (e.g. "red car") on a clip.

Writes results/prompt_<name>.json (summary and per-object first / last frame, mean score, median box size),
results/figures/prompt_<name>_objects.png (the crop of every tracked object at its largest box, to judge whether it
matches the attribute), the tracks cache/tracks/prompt_<name>.npy and an annotated video cache/outputs/prompt_<name>.mp4.

  .venv/bin/python sam_prompt_video.py --scen S06 --cam c041 --prompt "red car" --frames 300
  .venv/bin/python sam_prompt_video.py --video /path/to/clip.mp4 --prompt "white truck" --start 1 --frames 150
"""
import argparse
import os

import cv2
import numpy as np

from common import CACHE, OUT, ROOT, Timer, gpu_guard, peak_rss_gib, save_json, video_path
from sam_utils import build_sam, frame_folder, track_text

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--video", help="any video file")
src.add_argument("--scen", help="CityFlowV2 scenario (with --cam)")
ap.add_argument("--cam")
ap.add_argument("--prompt", default="car")
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--frames", type=int, default=300)
ap.add_argument("--max-obj", type=int, default=32)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--gpu-fraction", type=float, default=0.85)
args = ap.parse_args()
if args.scen and not args.cam:
    ap.error("--scen needs --cam")
gpu_guard(args.gpu_fraction)

path = args.video or video_path(args.scen, args.cam)
stem = os.path.splitext(os.path.basename(args.video))[0] if args.video else f"{args.scen}_{args.cam}"
name = f"{stem}_{args.start}_{args.frames}_{args.prompt.replace(' ', '-')}"
folder, n, (H, W) = frame_folder(path, args.start, args.frames, stem)
with Timer() as t_build:
    predictor = build_sam("sam3.1", args.max_obj, args.batch)
rows, _, stats = track_text(predictor, folder, args.start, args.prompt)

objs = []
for oid in np.unique(rows[:, 1]).astype(int) if len(rows) else []:
    r = rows[rows[:, 1] == oid]
    objs.append(dict(id=oid, first=int(r[:, 0].min()), last=int(r[:, 0].max()), frames=int(len(r)), mean_score=float(r[:, 6].mean()),
                     median_box_wh=[float(np.median(r[:, 4])), float(np.median(r[:, 5]))]))
stats.pop("vram_per_frame_gib")
res = dict(source=os.path.relpath(path, os.path.join(ROOT, "..", "..")), prompt=args.prompt, start=args.start, frame_size=[W, H], max_obj=args.max_obj, batch=args.batch,
           build_s=t_build.dt, **stats, peak_rss_gib=peak_rss_gib(), objects=len(objs),
           frames_with_detections=int(len(np.unique(rows[:, 0]))) if len(rows) else 0, per_object=objs)
print(f"{name}: {len(objs)} objects, {stats['fps']:.2f} fps, peak VRAM {stats['peak_vram_alloc_gib']:.1f} GiB")
save_json(res, f"prompt_{name}.json")
os.makedirs(os.path.join(CACHE, "tracks"), exist_ok=True)
np.save(os.path.join(CACHE, "tracks", f"prompt_{name}.npy"), rows)

# annotated video (inspection)
palette = [(0, 255, 0), (255, 64, 0), (0, 64, 255), (0, 255, 255), (255, 0, 255), (255, 255, 0)]  # BGR


def draw(img, f):
    for r in rows[rows[:, 0] == f]:
        x, y, w, h = (int(v) for v in r[2:6])
        c = palette[int(r[1]) % len(palette)]
        cv2.rectangle(img, (x, y), (x + w, y + h), c, 3)
        cv2.putText(img, f"#{int(r[1])} {r[6]:.2f}", (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    cv2.putText(img, f"frame {f}  prompt: \"{args.prompt}\"", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


os.makedirs(os.path.join(CACHE, "outputs"), exist_ok=True)
fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 10.0
vw = cv2.VideoWriter(os.path.join(CACHE, "outputs", f"prompt_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for i in range(n):
    vw.write(draw(cv2.imread(os.path.join(folder, f"{i}.jpg")), args.start + i))
vw.release()
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

# object sheet: every tracked object at its largest box (crop with 30 % context), id and mean score
tiles = []
for o in objs:
    r = rows[rows[:, 1] == o["id"]]
    b = r[int(np.argmax(r[:, 4] * r[:, 5]))]
    img = cv2.imread(os.path.join(folder, f"{int(b[0]) - args.start}.jpg"))
    x, y, w, h = b[2:6]
    m = 0.3 * max(w, h) + 4
    c = img[int(max(0, y - m)):int(min(H, y + h + m)), int(max(0, x - m)):int(min(W, x + w + m))]
    t = cv2.resize(c, (128, 128), interpolation=cv2.INTER_CUBIC)
    t = cv2.copyMakeBorder(t, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(t, f"#{o['id']} {o['mean_score']:.2f} {o['frames']}f", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(t)
if tiles:
    per = 8
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % per)
    sheet = np.vstack([np.hstack(tiles[i:i + per]) for i in range(0, len(tiles), per)])
    cv2.imwrite(os.path.join(OUT, "figures", f"prompt_{name}_objects.png"), sheet)
    print("figure", os.path.join(OUT, "figures", f"prompt_{name}_objects.png"))
