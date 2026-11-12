"""Run the C5 matching comparison on CityFlow ground-truth tracklets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from embed import FINE_TUNED, MODELS
from evaluate import SPLITS, compare

HERE = Path(__file__).resolve().parent
SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"
METHODS = ("none", "centering", "alphaQE", "DBA", "k-reciprocal")
EXTENDED_METHODS = ("uniform-gallery", "top-crop-gallery", "cross-camera-QE")


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def crop_sha256(crops, rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(bytes.fromhex(sha256(crops / row["path"])))
    return digest.hexdigest()


def embedding_cache_key(provenance):
    inputs = {key: value for key, value in provenance.items() if key != "evaluator_sha256"}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--weights", type=Path, default=Path("cache/weights"),
                        help="directory containing optional team fine-tuned checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=[*MODELS, *FINE_TUNED], default="siglip2_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--extended", action="store_true", help="also compare three crop and camera-aware variants")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.model == "siglip2_reid" and (args.dtype != "float32" or args.device not in ("cpu", "cuda")):
        parser.error("siglip2_reid uses --dtype float32 with --device cpu or cuda")

    index_files = {scene: args.crops / f"index_{scene}.json" for scene in SPLITS}
    index_data = {scene: path.read_bytes() for scene, path in index_files.items()}
    indices = {scene: json.loads(data) for scene, data in index_data.items()}
    for scene, rows in indices.items():
        if not rows:
            parser.error(f"No crops in {index_files[scene]}")

    system = platform.platform()
    # A changed crop or embedding setting must select a fresh cache.
    provenance = dict(model=args.model, dtype=args.dtype, device=args.device, batch_size=args.batch_size,
                      platform=system, mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
                      reference_commit=SOURCE_COMMIT, embed_sha256=sha256(HERE / "embed.py"),
                      lock_sha256=sha256(HERE / "uv.lock"),
                      index_sha256={scene: hashlib.sha256(data).hexdigest() for scene, data in index_data.items()},
                      crop_sha256={scene: crop_sha256(args.crops, rows) for scene, rows in indices.items()})
    if args.model in MODELS:
        provenance["model_revision"] = MODELS[args.model][1]
    else:
        provenance["checkpoint_sha256"] = sha256(args.weights / f"{args.model}.pt")
    cache = args.cache / embedding_cache_key(provenance)
    provenance["evaluator_sha256"] = sha256(HERE / "evaluate.py")
    cache.mkdir(parents=True, exist_ok=True)
    embeddings = {scene: cache / f"{args.model}_{scene}.npy" for scene in SPLITS}

    missing = [scene for scene, path in embeddings.items() if not path.exists()]
    if missing:
        with TemporaryDirectory(dir=cache) as folder:
            pending = Path(folder)
            subprocess.run([
                sys.executable, HERE / "embed.py", "--crops", args.crops, "--out", pending,
                "--scenes", *missing, "--model", args.model, "--weights", args.weights,
                "--device", args.device, "--dtype", args.dtype, "--batch-size", str(args.batch_size),
            ], check=True)
            for scene in missing:
                try:
                    os.link(pending / embeddings[scene].name, embeddings[scene])
                except FileExistsError:
                    pass  # Another run already published this split.

    evaluated = compare(indices, {scene: np.load(path) for scene, path in embeddings.items()}, extended=args.extended)
    references = json.loads((HERE / "results/reference-metrics.json").read_text())
    reference = references["models"].get(args.model, {})
    result = dict(provenance=provenance, reference_commit=SOURCE_COMMIT, reference_path=reference.get("source"),
                  platform=system, embedding_sha256={scene: sha256(path) for scene, path in embeddings.items()},
                  tracklets={scene: len({(r["cam"], r["tid"]) for r in rows}) for scene, rows in indices.items()},
                  crops={scene: len(rows) for scene, rows in indices.items()}, methods={})
    for method in METHODS + (EXTENDED_METHODS if args.extended else ()):
        original = reference.get("methods", {}).get(method, {})
        observed = {scene: evaluated[method][scene] for scene in SPLITS}
        delta = {scene: {k: observed[scene][k] - v for k, v in original[scene].items()}
                 for scene in SPLITS if scene in original}
        result["methods"][method] = dict(params=evaluated[method]["params"], observed=observed,
                                         original=original, delta=delta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        output = Path(folder) / args.out.name
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        output.replace(args.out)


if __name__ == "__main__":
    main()
