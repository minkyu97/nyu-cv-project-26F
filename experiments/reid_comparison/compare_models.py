import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModel,
    CLIPModel,
    SiglipModel,
)


MODEL_CONFIGS = {
    "dinov2": ("facebook/dinov2-small", AutoModel),
    "clip": ("openai/clip-vit-base-patch32", CLIPModel),
    "siglip": ("google/siglip-base-patch16-224", SiglipModel),
}


def load_manifest(path):
    path = Path(path).resolve()
    df = pd.read_csv(path, dtype=str)

    required = {"image_path", "vehicle_id", "camera_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    if df[list(required)].isna().any().any():
        raise ValueError("Manifest contains missing labels or paths")

    paths = []
    for name in df["image_path"]:
        image_path = Path(name)
        if not image_path.is_absolute():
            image_path = path.parent / image_path

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        paths.append(image_path)

    return df, paths


def pad_to_square(image):
    """Pad a vehicle crop to a square without distorting it."""
    width, height = image.size
    size = max(width, height)

    left = (size - width) // 2
    top = (size - height) // 2
    right = size - width - left
    bottom = size - height - top

    return ImageOps.expand(
        image,
        border=(left, top, right, bottom),
        fill=(128, 128, 128),
    )


def extract_embeddings(name, image_paths, device):
    checkpoint, model_class = MODEL_CONFIGS[name]

    print(f"\nLoading {name}: {checkpoint}", flush=True)

    processor = AutoImageProcessor.from_pretrained(checkpoint)

    processor.do_resize = True
    processor.size = {"height": 224, "width": 224}

    if hasattr(processor, "do_center_crop"):
        processor.do_center_crop = False
    model = model_class.from_pretrained(checkpoint).to(device)
    model.eval()

    features_list = []
    total_time = 0.0

    for i, path in enumerate(image_paths):
        with Image.open(path) as img:
            image = pad_to_square(img.convert("RGB"))

        inputs = processor(
            images=image,
            return_tensors="pt",
        ).to(device)

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():
            if name == "dinov2":
                outputs = model(**inputs)
                features = outputs.last_hidden_state[:, 0, :]
            else:
                features = model.get_image_features(**inputs)

            features = torch.nn.functional.normalize(
                features.float(), dim=-1
            )

        if device.startswith("cuda"):
            torch.cuda.synchronize()

        total_time += time.perf_counter() - start
        features_list.append(features.cpu().numpy()[0])

        if (i + 1) % 20 == 0:
            print(
                f"{name}: {i + 1}/{len(image_paths)}",
                flush=True,
            )

    embeddings = np.stack(features_list).astype("float32")

    del model
    return embeddings, total_time


def evaluate_reid(embeddings, df):
    ids = df["vehicle_id"].to_numpy()
    cameras = df["camera_id"].to_numpy()

    # Normalized embeddings: dot product = cosine similarity.
    similarities = embeddings @ embeddings.T

    rank1_values = []
    average_precisions = []

    for query_idx in range(len(df)):
        # Only search images from OTHER cameras.
        gallery_indices = np.flatnonzero(
            cameras != cameras[query_idx]
        )

        if len(gallery_indices) == 0:
            continue

        positives = (
            ids[gallery_indices] == ids[query_idx]
        )

        # Skip queries without a cross-camera match.
        if not positives.any():
            continue

        scores = similarities[query_idx, gallery_indices]
        ranking = np.argsort(-scores, kind="stable")
        ranked_positives = positives[ranking]

        rank1_values.append(float(ranked_positives[0]))

        hit_positions = np.flatnonzero(ranked_positives) + 1
        precision_at_hits = (
            np.arange(1, len(hit_positions) + 1)
            / hit_positions
        )
        average_precisions.append(
            float(precision_at_hits.mean())
        )

    if not rank1_values:
        raise ValueError(
            "No valid cross-camera queries found"
        )

    return {
        "rank1": float(np.mean(rank1_values)),
        "mAP": float(np.mean(average_precisions)),
        "num_queries": len(rank1_values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", default="data/crops/manifest.csv"
    )
    parser.add_argument(
        "--output", default="results"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_CONFIGS),
        default=list(MODEL_CONFIGS),
    )
    args = parser.parse_args()

    df, paths = load_manifest(args.manifest)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Images: {len(paths)}")
    print(f"Unique vehicles: {df.vehicle_id.nunique()}")

    results = []

    for name in args.models:
        embeddings, elapsed = extract_embeddings(
            name, paths, device
        )

        metrics = evaluate_reid(embeddings, df)

        np.save(
            output_dir / f"{name}_embeddings.npy",
            embeddings,
        )

        result = {
            "model": name,
            "checkpoint": MODEL_CONFIGS[name][0],
            "embedding_dim": embeddings.shape[1],
            "rank1": metrics["rank1"],
            "mAP": metrics["mAP"],
            "num_queries": metrics["num_queries"],
            "seconds_per_image": elapsed / len(paths),
        }

        results.append(result)
        print(f"\n{name} results: {result}", flush=True)

        results_path = output_dir / "model_comparison.csv"

        new_results = pd.DataFrame(results)

        if results_path.exists():
            previous_results = pd.read_csv(results_path)

            combined = pd.concat(
                [previous_results, new_results],
                ignore_index=True,
            )

            combined = combined.drop_duplicates(
                subset=["model"],
                keep="last",
            )
        else:
            combined = new_results

        combined.to_csv(results_path, index=False)


    print("\nSaved model comparison results.")


if __name__ == "__main__":
    main()
