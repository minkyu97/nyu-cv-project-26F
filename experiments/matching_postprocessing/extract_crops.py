"""Extract the CityFlow ground-truth crops used by the C5 benchmark."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate import SPLITS, TRAIN_SPLITS

PAD = 0.05
MAX_SIDE = 320


def sample_rows(rows, count):
    if len(rows) <= count:
        return rows
    return rows[np.linspace(0, len(rows) - 1, count).round().astype(int)]


def extract_camera(camera, scene, offset, count, output):
    tracks = np.loadtxt(camera / "gt/gt.txt", delimiter=",", ndmin=2)[:, :6]
    wanted, tracklets = defaultdict(list), {}
    for track_id in np.unique(tracks[:, 1]):
        rows = tracks[tracks[:, 1] == track_id]
        rows = rows[np.argsort(rows[:, 0])]
        tracklets[int(track_id)] = (int(rows[0, 0]), int(rows[-1, 0]), len(rows))
        for row in sample_rows(rows, count):
            wanted[int(row[0])].append((int(track_id), row[2:6]))
    if not wanted:
        return []

    destination = output / scene / camera.name
    destination.mkdir(parents=True, exist_ok=True)
    fps = 8.0 if (scene, camera.name) == ("S03", "c015") else 10.0
    capture = cv2.VideoCapture(str(camera / "vdo.avi"))
    index = []
    try:
        # Read in frame order and preserve the reference crop geometry and JPEG settings.
        for frame_id in range(1, max(wanted) + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{scene}/{camera.name}: could not decode frame {frame_id}")
            if frame_id not in wanted:
                continue
            height, width = frame.shape[:2]
            for track_id, (x, y, w, h) in wanted[frame_id]:
                x0, y0 = int(max(0, x - PAD * w)), int(max(0, y - PAD * h))
                x1, y1 = int(min(width, x + w * (1 + PAD))), int(min(height, y + h * (1 + PAD)))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                crop = frame[y0:y1, x0:x1]
                scale = MAX_SIDE / max(crop.shape[:2])
                if scale < 1:
                    crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                                      interpolation=cv2.INTER_AREA)
                path = destination / f"{camera.name}_{track_id}_{frame_id}.jpg"
                if not cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise OSError(f"Could not write {path}")
                first, last, frames = tracklets[track_id]
                index.append(dict(scen=scene, cam=camera.name, tid=track_id, frame=frame_id,
                                  box=[float(v) for v in (x, y, w, h)], t=offset + (frame_id - 1) / fps,
                                  path=str(path.relative_to(output)), tr_first=first, tr_last=last, tr_n=frames))
    finally:
        capture.release()
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scen", nargs="+", choices=(*TRAIN_SPLITS, *SPLITS), default=SPLITS)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a new directory to regenerate crops.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Publish JPEGs and their indexes together after all requested scenes complete.
    with TemporaryDirectory(dir=args.out.parent) as folder:
        output = Path(folder)
        for scene in args.scen:
            timestamps = (args.dataset / "cam_timestamp" / f"{scene}.txt").read_text().splitlines()
            offsets = {}
            for line in timestamps:
                parts = line.split()
                if len(parts) >= 2:
                    offsets[parts[0]] = float(parts[1])
            index = []
            split = "train" if scene in TRAIN_SPLITS else "validation"
            for camera in sorted((args.dataset / split / scene).glob("c*")):
                crops = extract_camera(camera, scene, offsets[camera.name], args.k, output)
                index.extend(crops)
                print(f"{scene} {camera.name}: {len(crops)} crops", flush=True)
            if not index:
                raise ValueError(f"{scene}: no crops extracted from {args.dataset}")
            (output / f"index_{scene}.json").write_text(json.dumps(index))
        output.rename(args.out)


if __name__ == "__main__":
    main()
