"""Run the C5 matching comparison on CityFlow ground-truth tracklets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from embed import FINE_TUNED, MODELS, build_embedder, encode_scene
from evaluate import SPLITS, compare

HERE = Path(__file__).resolve().parent
SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def crop_sha256(crops, rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(bytes.fromhex(sha256(crops / row["path"])))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--weights", type=Path, default=Path("cache/weights"),
                        help="directory containing optional team fine-tuned checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=[*MODELS, *FINE_TUNED], default="siglip2_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=32)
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
    cache = args.cache / hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    provenance["evaluator_sha256"] = sha256(HERE / "evaluate.py")
    cache.mkdir(parents=True, exist_ok=True)
    embeddings = {scene: cache / f"{args.model}_{scene}.npy" for scene in SPLITS}

    missing = [scene for scene, path in embeddings.items() if not path.exists()]
    if missing:
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.5, torch.device(args.device).index)
        encode = build_embedder(args.model, args.device, getattr(torch, args.dtype), args.weights)
        with TemporaryDirectory(dir=cache) as folder:
            pending = Path(folder)
            for scene in missing:
                start = perf_counter()
                features = encode_scene(encode, args.crops, indices[scene], args.batch_size)
                elapsed = perf_counter() - start
                np.save(pending / embeddings[scene].name, features)
                print(f"{args.model} {scene}: {features.shape} in {elapsed:.1f}s ({len(features) / elapsed:.0f} crops/s)", flush=True)
            for scene in missing:
                try:
                    os.link(pending / embeddings[scene].name, embeddings[scene])
                except FileExistsError:
                    pass  # Another run already published this split.
        del encode

    evaluated = compare(indices, {scene: np.load(path) for scene, path in embeddings.items()})
    references = json.loads((HERE / "results/reference-metrics.json").read_text())
    reference = references["models"].get(args.model, {})
    result = dict(provenance=provenance, reference_commit=SOURCE_COMMIT, reference_path=reference.get("source"),
                  platform=system, embedding_sha256={scene: sha256(path) for scene, path in embeddings.items()},
                  tracklets={scene: len({(r["cam"], r["tid"]) for r in rows}) for scene, rows in indices.items()},
                  crops={scene: len(rows) for scene, rows in indices.items()}, methods={})
    for method in evaluated:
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
