"""Run the reference C5 comparison on CityFlow ground-truth tracklets."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"
REVISIONS = {
    "siglip2_b": "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
    "clipreid_pt_c05": "44e911547f3949c621091ef44305a1f8dcbea4e3",
    "siglip2_reid": "643113dadc18d2b5ad4ff4d7647982542151c4ed",
}
SPLITS = ("S02", "S05")
METHODS = ("none", "centering", "alphaQE", "DBA", "k-reciprocal")
REPORTED_MAP = {
    "clipreid_pt_c05": dict(zip(METHODS, (0.322, 0.326, 0.324, 0.327, 0.349))),
    "siglip2_reid": dict(zip(METHODS, (0.676, 0.675, 0.691, 0.699, 0.705))),
}


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(experiments, script, *args):
    subprocess.run([sys.executable, experiments / script, *map(str, args)], cwd=experiments, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=[*REVISIONS, "ft_siglip2b_s134", "ft_clipreid_s134"], default="siglip2_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.model == "siglip2_reid" and (args.dtype != "float32" or args.device not in ("cpu", "cuda")):
        parser.error("siglip2_reid uses --dtype float32 with --device cpu or cuda")
    args.source, args.crops, args.cache = (path.resolve() for path in (args.source, args.crops, args.cache))
    git = ["git", "-C", str(args.source)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != SOURCE_COMMIT:
        parser.error(f"--source must be checked out at {SOURCE_COMMIT}")

    index_files = {scene: args.crops / f"index_{scene}.json" for scene in SPLITS}
    indices = {scene: json.loads(path.read_text()) for scene, path in index_files.items()}
    provenance = dict(model=args.model, dtype=args.dtype, device=args.device,
                      index_sha256={scene: sha256(path) for scene, path in index_files.items()})
    revision = REVISIONS.get(args.model)
    weights = args.source / "experiments/weights"
    if revision:
        provenance["model_revision"] = revision
    else:
        provenance["checkpoint_sha256"] = sha256(weights / f"{args.model}.pt")
    cache = args.cache / hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    embeddings = {scene: cache / f"{args.model}_{scene}.npy" for scene in SPLITS}

    with TemporaryDirectory(dir=cache) as folder:
        root = Path(folder)
        experiments = root / "experiments"
        experiments.mkdir()
        for name in ("common.py", "reid_models.py", "rerank.py", "exp4b_embed.py", "alt4_matching.py"):
            (experiments / name).write_bytes(subprocess.check_output([*git, "show", f"{SOURCE_COMMIT}:experiments/{name}"]))
        subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
        subprocess.run(["git", "apply", Path(__file__).with_name("compat.patch").resolve()], cwd=root, check=True)
        if not revision:
            (experiments / "weights").symlink_to(weights, target_is_directory=True)
        missing = [scene for scene, path in embeddings.items() if not path.exists()]
        if missing:
            pending = root / "embeddings"
            run(experiments, "exp4b_embed.py", "--crops", args.crops, "--emb", pending, "--scen", *missing,
                "--models", args.model, "--device", args.device, "--dtype", args.dtype, "--bs", args.batch_size,
                *(["--revision", revision] if revision else []))
            for scene in missing:
                (pending / embeddings[scene].name).replace(embeddings[scene])
        run(experiments, "alt4_matching.py", "--crops", args.crops, "--emb", cache,
            "--models", args.model, "--matching-only")
        evaluated = json.loads((experiments / "results/alt4_matching_S02_S05.json").read_text())[args.model]

    if args.model in REPORTED_MAP:
        reference = {f"C5 {method}": {"S05": {"mAP": value}} for method, value in REPORTED_MAP[args.model].items()}
        reference_path = "REPORT.md §9.3.5 (rounded S05 mAP)"
    else:
        reference_path = "results/alt4_matching_S02_S05.json"
        reference = json.loads(subprocess.check_output(
            [*git, "show", f"{SOURCE_COMMIT}:experiments/{reference_path}"]
        ))[args.model]
    result = dict(provenance=provenance, reference_commit=SOURCE_COMMIT, reference_path=reference_path,
                  platform=platform.platform(), embedding_sha256={scene: sha256(path) for scene, path in embeddings.items()},
                  tracklets={scene: len({(r["cam"], r["tid"]) for r in rows}) for scene, rows in indices.items()},
                  crops={scene: len(rows) for scene, rows in indices.items()}, methods={})
    for method in METHODS:
        key = f"C5 {method}"
        original = reference[key]
        observed = {scene: evaluated[key][scene] for scene in SPLITS}
        delta = {scene: {k: observed[scene][k] - v for k, v in original[scene].items()}
                 for scene in SPLITS if scene in original}
        result["methods"][method] = dict(params=evaluated[key]["params"], observed=observed, original=original, delta=delta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        output = Path(folder) / args.out.name
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        output.replace(args.out)


if __name__ == "__main__":
    main()
