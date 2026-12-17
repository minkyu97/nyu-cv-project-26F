import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def prepare_dataset(dataset_root, output_dir, scenario, stride, max_per_track, split):
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    scenario_dir = dataset_root / split / scenario

    for camera_dir in sorted(scenario_dir.glob("c*")):
        camera_id = camera_dir.name
        gt_file = camera_dir / "gt" / "gt.txt"
        video_file = camera_dir / "vdo.avi"

        if not gt_file.exists() or not video_file.exists():
            continue

        print(f"Processing {scenario}/{camera_id}")

        annotations = defaultdict(list)

        with open(gt_file, newline="") as f:
            reader = csv.reader(f)

            for row in reader:
                frame, vehicle_id, x, y, w, h = map(
                    int, map(float, row[:6])
                )

                annotations[frame].append(
                    (vehicle_id, x, y, w, h)
                )

        # Collect eligible frames for each vehicle track.
        track_frames = defaultdict(list)

        for frame_id, objects in sorted(annotations.items()):
            if frame_id % stride != 0:
                continue

            for vehicle_id, x, y, w, h in objects:
                if w > 0 and h > 0:
                    track_frames[vehicle_id].append(frame_id)

        # Select frames evenly across each track.
        selected_frames = {}

        for vehicle_id, frames in track_frames.items():
            frames = sorted(set(frames))
            count = min(max_per_track, len(frames))

            indices = np.linspace(
                0, len(frames) - 1, count, dtype=int
            )

            selected_frames[vehicle_id] = {
                frames[i] for i in indices
            }

        cap = cv2.VideoCapture(str(video_file))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_file}")

        frame_number = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1

            if frame_number % stride != 0:
                continue

            height, width = frame.shape[:2]

            for vehicle_id, x, y, w, h in annotations.get(
                frame_number, []
            ):
                if frame_number not in selected_frames.get(vehicle_id, set()):
                    continue

                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(width, x + w)
                y2 = min(height, y + h)

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]

                filename = (
                    f"{scenario}_{camera_id}_"
                    f"{vehicle_id}_{frame_number}.jpg"
                )

                path = output_dir / filename

                if not cv2.imwrite(str(path), crop):
                    raise RuntimeError(f"Could not save {path}")

                rows.append({
                    "image_path": str(path.resolve()),
                    "vehicle_id": f"{scenario}_{vehicle_id}",
                    "camera_id": camera_id,
                    "frame": frame_number,
                })


        cap.release()

    manifest_path = output_dir / "manifest.csv"

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "vehicle_id",
                "camera_id",
                "frame",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} crops")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="../../dataset/AICity22_Track1_MTMC_Tracking",
    )
    parser.add_argument(
        "--output", default="data/crops"
    )
    parser.add_argument(
        "--scenario", default="S03"
    )
    parser.add_argument(
        "--stride", type=int, default=30
    )
    parser.add_argument(
        "--max-per-track", type=int, default=3
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="train",
    )

    args = parser.parse_args()

    prepare_dataset(
        args.dataset,
        args.output,
        args.scenario,
        args.stride,
        args.max_per_track,
        args.split,
    )
