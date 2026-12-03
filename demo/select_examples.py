"""Choose and cut the example query photos of the Search tab: six crops of S05 vehicles, cut from the videos at their
ground-truth boxes, written to examples/ with examples.json.

  uv run python select_examples.py --index <final S05 index> --checkpoint <fine-tuned checkpoint>
                                   [--dataset <CityFlowV2 root>] [--out examples] [--sheet cache/example_candidates.jpg]

This is a selection for the demo, not an evaluation: S05 is the evaluated scenario of the system, and its ground truth
(gt.txt of each camera, and the GT vehicle id of each sighting in the index's gt_labels.json) is used here only to make
sure that each example shows what the demo is for. The criteria, applied in this order:

1. Six different cameras, and vehicles that look different from each other (another type or another colour). This is
   judged by eye: --sheet writes every candidate that meets criteria 2 to 4 on one sheet, grouped by camera, and the six
   chosen vehicles are fixed in CHOSEN below, each with a short note on its look.
2. The vehicle has correct sightings (by gt_labels.json) in at least three other cameras of the index, and the first
   suggested timeline of the example's search contains at least two of them, so that the Timeline tab has something to
   show.
3. The example's search, as the demo runs it (the example's JPEG embedded as it is; the initial options of the demo: the
   index's scenario, 10 results and the index's threshold), lists the vehicle's own sighting in its camera first and a
   correct sighting in another camera within the first three ranks, so that no example ends in "Not found". The six
   are not all the easiest cases: in four of them the first correct sighting in another camera is second with a
   similarity above 0.9, in one it is second at 0.89, and in one third at 0.77, just above the threshold of 0.74.
4. The crop is cut at the GT box where the vehicle is largest (box area) among its boxes in the camera that are not cut
   by the image border (no side within 2 px of it), with a margin of 5 % of the box on each side (clipped to the frame),
   and scaled down to a longest side of 400 px (INTER_AREA); a vehicle whose crop would have a longest side below 320
   px is not used. The crop is stored as JPEG, at quality 90, or lower in steps of 5 until it is at most 60 KB.

The search and the suggestions are those of session.search (vehicle_search.search and vehicle_search.suggest with the
index's matching method). Everything is deterministic: the frames are decoded with OpenCV, the crop is resized and
encoded the same way each time, and the embedding runs on the CPU by default, as the demo's --device cpu.
"""
import argparse
import io
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

import session as ss
from vehicle_search import config, dataset
from vehicle_search.search import Searcher

SCENARIO = "S05"
OTHER_CAMERAS = 3     # criterion 2: correct sightings in at least this many other cameras
SUGGESTED = 2         # criterion 2: of which at least this many in the first suggestion
FIRST_RANK = 3        # criterion 3: a correct sighting in another camera at this rank or better
BORDER = 2            # px: a box this close to the image border is cut by it (as render.truncated)
MARGIN = 0.05         # crop margin, share of the box on each side (as the index's crops)
SIDE, MIN_SIDE = 400, 320  # longest side of the crop (px), and the least a crop must have before scaling
MAX_BYTES, QUALITY = 60_000, 90
TOP_K = 10            # the demo's initial number of results

# The six examples (criterion 1): (camera, GT vehicle id, note on the look). Chosen by eye from the sheet of all
# candidates (--sheet); criteria 2 to 4 are checked again for each when the examples are written.
CHOSEN = [
    ("c017", 354, "Blue compact SUV, seen from the front"),
    ("c022", 420, "White convertible coupe with a black soft top and stripes on the bonnet, from the front"),
    ("c026", 431, "Dark red sedan, from the front; a harder case, its first correct sighting in another camera is third "
                  "and scores just above the threshold"),
    ("c029", 486, "Green city bus, from the front"),
    ("c033", 448, "Black off-road SUV with round headlights and a grille guard, from the front"),
    ("c034", 476, "Silver minivan, from the side; its first correct sighting in another camera scores lower than for the "
                  "other examples"),
]


@dataclass
class Candidate:
    camera: str
    vehicle: int
    frame: int
    box: tuple            # GT box (x, y, w, h) in pixels
    crop: tuple           # crop rectangle (x0, y0, x1, y1) in pixels
    jpeg: bytes = b""
    others: tuple = ()    # other cameras with a correct sighting of the vehicle in the index
    own: object = None    # the first hit (Hit) of the search
    first: object = None  # the first correct hit in another camera (Hit), or None
    suggested: tuple = () # other cameras of the correct sightings in the first suggestion
    found: bool = False
    suggestion: object = None  # the first suggestion (Suggestion), or None
    note: str = ""

    def qualifies(self):
        return (len(self.others) >= OTHER_CAMERAS and len(self.suggested) >= SUGGESTED and self.found
                and self.own is not None and self.first is not None and self.first.rank <= FIRST_RANK)


def truncated(box, width, height):
    x, y, w, h = box
    return x <= BORDER or y <= BORDER or x + w >= width - BORDER or y + h >= height - BORDER


def crop_rect(box, width, height):
    x, y, w, h = box
    return (int(max(0, x - MARGIN * w)), int(max(0, y - MARGIN * h)),
            int(min(width, x + w * (1 + MARGIN))), int(min(height, y + h * (1 + MARGIN))))


def largest_box(rows, width, height):
    """The GT row [frame, id, x, y, w, h] with the largest box that is not cut by the border (earliest frame on ties),
    or None."""
    best = None
    for r in rows[np.argsort(rows[:, 0], kind="stable")]:
        box = tuple(float(v) for v in r[2:6])
        if not truncated(box, width, height) and (best is None or box[2] * box[3] > best[2][2] * best[2][3]):
            best = (int(r[0]), int(r[1]), box)
    return best


def read_frames(path, frames):
    """{frame: BGR image} for 1-based frame numbers, each read after a seek."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    out = {}
    for f in sorted(set(frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {f} of {path}")
        out[f] = im
    cap.release()
    return out


def encode(bgr):
    """Crop (BGR) -> JPEG bytes: scaled down to a longest side of SIDE px, at most MAX_BYTES."""
    s = SIDE / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA)
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    for q in range(QUALITY, 40, -5):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, optimize=True)
        if buf.tell() <= MAX_BYTES:
            return buf.getvalue()
    raise ValueError("the crop does not fit in the size limit")


def correct_cameras(index, labels, vehicle):
    return sorted({x["camera"] for x in index.sightings if x["scenario"] == SCENARIO and labels[x["sighting_id"]] == vehicle})


def evaluate(c, searcher, labels, options):
    """Criteria 2 and 3 for a candidate whose crop is cut (c.jpeg): the demo's search of the example."""
    index = searcher.index
    c.others = tuple(x for x in correct_cameras(index, labels, c.vehicle) if x != c.camera)
    img = Image.open(io.BytesIO(c.jpeg)).convert("RGB")  # the example as the demo reads it
    s = ss.search(ss.Session(options=options), index, searcher.embed(img), None, options)
    hits = s.result.hits
    c.found = s.result.found
    ok = [h for h in hits if labels[h.sighting_id] == c.vehicle]
    c.own = hits[0] if hits and hits[0].camera == c.camera and labels[hits[0].sighting_id] == c.vehicle else None
    c.first = next((h for h in ok if h.camera != c.camera), None)
    sg = s.suggestions.suggestions[0] if s.suggestions is not None and s.suggestions.found else None
    c.suggested = tuple(sorted({h.camera for h in (sg.sightings if sg else []) if labels[h.sighting_id] == c.vehicle
                                and h.camera != c.camera}))
    c.suggestion = sg
    return c


def candidates(root, index, labels, pairs=None):
    """Candidates of criterion 4 (with their crop cut) for every GT vehicle of every camera that has correct sightings
    in at least OTHER_CAMERAS other cameras; pairs: only these (camera, vehicle)."""
    cams = {c["camera"]: c for c in index.manifest["cameras"] if c["scenario"] == SCENARIO}
    by = defaultdict(set)
    for x in index.sightings:
        if x["scenario"] == SCENARIO and labels[x["sighting_id"]] >= 0:
            by[labels[x["sighting_id"]]].add(x["camera"])
    out = []
    for cam in sorted(cams):
        if pairs is not None and cam not in {p[0] for p in pairs}:
            continue
        W, H = cams[cam]["width"], cams[cam]["height"]
        gt = dataset.load_gt(root, SCENARIO, cam)
        picks = []
        for v in np.unique(gt[:, 1]).astype(int).tolist():
            if (pairs is not None and (cam, v) not in pairs) or cam not in by[v] or len(by[v] - {cam}) < OTHER_CAMERAS:
                continue
            best = largest_box(gt[gt[:, 1] == v], W, H)
            if best is None:
                continue
            rect = crop_rect(best[2], W, H)
            if max(rect[2] - rect[0], rect[3] - rect[1]) < MIN_SIDE:
                continue
            picks.append(Candidate(cam, v, best[0], best[2], rect))
        if not picks:
            continue
        frames = read_frames(dataset.video_path(root, SCENARIO, cam), [p.frame for p in picks])
        for p in picks:
            x0, y0, x1, y1 = p.crop
            p.jpeg = encode(frames[p.frame][y0:y1, x0:x1])
        out += picks
        print(f"{cam}: {len(picks)} candidates", file=sys.stderr)
    return out


def describe(c):
    return (f"{c.camera} #{c.vehicle}: own {c.own.score:.2f} | first other {c.first.camera} rank {c.first.rank} "
            f"{c.first.score:.2f} | {len(c.others)} other cameras, {len(c.suggested)} in Suggestion A"
            if c.qualifies() else f"{c.camera} #{c.vehicle}: does not qualify")


def sheet(cands, path):
    """All qualifying candidates on one sheet, a row per camera, each with its vehicle id and search figures."""
    tw, th, cols = 200, 150, 10
    by = defaultdict(list)
    for c in cands:
        by[c.camera].append(c)
    rows = sum((len(v) + cols - 1) // cols for v in by.values())
    im = Image.new("RGB", (cols * tw + 60, rows * (th + 30) + 10), "white")
    d, y = ImageDraw.Draw(im), 5
    for cam in sorted(by):
        for i, c in enumerate(by[cam]):
            if i and i % cols == 0:
                y += th + 30
            t = Image.open(io.BytesIO(c.jpeg))
            t.thumbnail((tw - 8, th - 8))
            x = 60 + (i % cols) * tw
            im.paste(t, (x, y))
            d.text((x, y + th - 6), f"#{c.vehicle} r{c.first.rank} {c.first.score:.2f} A{len(c.suggested)}", fill="black")
        d.text((5, y + 5), cam, fill="black")
        y += th + 30
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    im.save(path, quality=85)


def why(c):
    held = "all of them" if c.suggested == c.others else f"{len(c.suggested)} of them ({', '.join(c.suggested)})"
    return (f"{c.note}. Correct sightings in {len(c.others)} other cameras ({', '.join(c.others)}); its own sighting in "
            f"{c.camera} ranks first ({c.own.score:.2f}); the first correct sighting in another camera is {c.first.camera} at "
            f"rank {c.first.rank} ({c.first.score:.2f}); the first suggested timeline holds {held}.")


def write(chosen, out):
    os.makedirs(out, exist_ok=True)
    items = []
    for c in chosen:
        name = f"{SCENARIO.lower()}_{c.camera}_{c.vehicle}.jpg"
        with open(os.path.join(out, name), "wb") as f:
            f.write(c.jpeg)
        w, h = Image.open(io.BytesIO(c.jpeg)).size
        items.append(dict(file=name, scenario=SCENARIO, camera=c.camera, vehicle=c.vehicle, frame=c.frame,
                          box=[int(v) if v == int(v) else round(v, 1) for v in c.box], size=[w, h], why=why(c)))
    text = json.dumps(dict(scenario=SCENARIO, examples=items), indent=1)
    text = re.sub(r"\[\n\s+([^\[\]{}]*?)\n\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)  # [x, y, w, h] on one line
    with open(os.path.join(out, "examples.json"), "w") as f:
        f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--index", required=True, help="the final S05 index (with gt_labels.json and a linking)")
    ap.add_argument("--checkpoint", default=None, help="checkpoint of the fine-tuned embedder of the index")
    ap.add_argument("--dataset", default=None, help="CityFlowV2 root (default: the repository's dataset/)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"], help="device of the embedder (default cpu)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples"))
    ap.add_argument("--sheet", default=None, help="also evaluate every candidate and write them on this sheet (JPEG)")
    a = ap.parse_args()
    root = a.dataset or config.project_path(config.DEFAULTS["paths"]["dataset"])
    searcher = Searcher(a.index, a.checkpoint, a.device)
    index = searcher.index
    with open(os.path.join(a.index, "gt_labels.json")) as f:
        labels = json.load(f)["labels"]
    options = ss.Options(scenario=SCENARIO, top_k=TOP_K, threshold=float(index.manifest["threshold"] or 0.0))
    notes = {(cam, v): n for cam, v, n in CHOSEN}
    cands = candidates(root, index, labels, None if a.sheet else set(notes))
    for c in cands:
        evaluate(c, searcher, labels, options)
        c.note = notes.get((c.camera, c.vehicle), "")
    if a.sheet:
        good = [c for c in cands if c.qualifies()]
        for c in good:
            print(describe(c))
        print(f"{len(good)} of {len(cands)} candidates qualify", file=sys.stderr)
        sheet(good, a.sheet)
    chosen = [next((c for c in cands if (c.camera, c.vehicle) == k), None) for k in notes]
    if not chosen:  # CHOSEN is empty: only the sheet of the candidates was asked for
        return
    bad = [k for k, c in zip(notes, chosen) if c is None or not c.qualifies()]
    if bad or len({c.camera for c in chosen}) != len(chosen):
        sys.exit(f"the chosen examples do not meet the criteria: {bad or 'two in one camera'}")
    for c in chosen:
        print(describe(c))
    write(chosen, a.out)
    print(f"wrote {len(chosen)} examples to {a.out}")


if __name__ == "__main__":
    main()
