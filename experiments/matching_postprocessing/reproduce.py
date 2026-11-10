"""Reproduce C5 on CityFlow ground-truth tracklets using the original Re-ID backbone and reranker."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

SOURCE_COMMIT = "f38b08f1c3fde08a8684129b99eee6343d97b733"
SIGLIP_REPO = "google/siglip2-base-patch16-256"
SIGLIP_REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
CLIP_REID_REPO = "occurra/vehicle_vit_clip_reid"
CLIP_REID_REVISION = "44e911547f3949c621091ef44305a1f8dcbea4e3"
SIGLIP_REID_REPO = "occurra/vehicle_reid_siglip2_naflex_512d"
SIGLIP_REID_REVISION = "643113dadc18d2b5ad4ff4d7647982542151c4ed"
REPORTED_MAP = {
    "clipreid_pt_c05": {"none": 0.322, "centering": 0.326, "alphaQE": 0.324, "DBA": 0.327, "k-reciprocal": 0.349},
    "siglip2_reid": {"none": 0.676, "centering": 0.675, "alphaQE": 0.691, "DBA": 0.699, "k-reciprocal": 0.705},
}
SPLITS = ("S02", "S05")
GRIDS = {
    "none": [{}],
    "centering": [{}],
    "alphaQE": [dict(k=k, alpha=a) for k in (3, 5, 10) for a in (1, 3)],
    "DBA": [dict(k=k, alpha=a) for k in (2, 3, 5) for a in (1, 3)],
    "k-reciprocal": [dict(k1=k1, k2=k2, lam=l) for k1 in (10, 20) for k2 in (3, 6) for l in (0.3, 0.6)],
}


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def siglip2_reid_encoder(device):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from transformers import Siglip2ImageProcessor

    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    path = hf_hub_download(
        SIGLIP_REID_REPO, "vehicle_reid_siglip2_naflex_512d.onnx", revision=SIGLIP_REID_REVISION,
    )
    session = ort.InferenceSession(path, providers=providers)
    if session.get_providers()[0] != providers[0]:
        raise ValueError(f"Could not start the requested ONNX provider: {providers[0]}")
    processor = Siglip2ImageProcessor(
        max_num_patches=256, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=Image.BILINEAR,
    )

    def embed(images):
        batch = processor(images=images, return_tensors="np")
        vectors = session.run(None, {
            "pixel_values": batch["pixel_values"].astype(np.float32),
            "pixel_attention_mask": batch["pixel_attention_mask"].astype(np.int64),
            "spatial_shapes": batch["spatial_shapes"].astype(np.int64),
        })[0]
        return l2n(vectors)

    return embed


def build_encoder(args):
    if args.model == "siglip2_reid":
        return siglip2_reid_encoder(args.device)

    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from reid_models import HALF, _ClipViT, _HFImageTower, load_finetuned, to_tensor

    if args.model == "siglip2_b":
        weights = snapshot_download(
            SIGLIP_REPO, revision=SIGLIP_REVISION,
            allow_patterns=["config.json", "model.safetensors"],
        )
        model, size, norm = _HFImageTower(weights, "siglip"), 256, HALF
    elif args.model == "clipreid_pt_c05":
        weights = hf_hub_download(
            CLIP_REID_REPO, "vehicle_vit_clip_reid.pth", revision=CLIP_REID_REVISION,
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model, size, norm = _ClipViT(), 256, HALF
        model.load_state_dict({k.removeprefix("image_encoder."): v for k, v in state.items()
                               if k.startswith("image_encoder.")})
    else:
        model, size, norm = load_finetuned(args.model)
    dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
    model = model.to(args.device, dtype).eval()

    @torch.inference_mode()
    def embed(images):
        pixels = to_tensor(images, size, norm).to(args.device, dtype)
        vectors = model(pixels)
        if args.model == "clipreid_pt_c05":
            vectors = torch.cat(vectors, dim=1)
        return torch.nn.functional.normalize(vectors.float(), dim=1).cpu().numpy()

    return embed


def encode(args, indices):
    if all((args.cache / f"{args.model}_{s}.npy").exists() for s in indices):
        return

    from PIL import Image

    embed = build_encoder(args)
    for scenario, index in indices.items():
        target = args.cache / f"{args.model}_{scenario}.npy"
        if target.exists():
            continue
        start = time.monotonic()
        batches = []
        for i in range(0, len(index), args.batch_size):
            images = []
            for row in index[i:i + args.batch_size]:
                with Image.open(args.crops / row["path"]) as image:
                    images.append(image.convert("RGB"))
            batches.append(embed(images))
            if i % (args.batch_size * 50) == 0:
                print(f"{scenario}: {i + len(images)}/{len(index)} crops", flush=True)
        embeddings = np.concatenate(batches)
        if not np.isfinite(embeddings).all():
            raise ValueError(f"{scenario}: non-finite embeddings")
        with tempfile.TemporaryDirectory(dir=args.cache) as temp:
            temporary = Path(temp) / target.name
            np.save(temporary, embeddings)
            temporary.replace(target)
        print(f"{scenario}: {embeddings.shape} in {time.monotonic() - start:.1f}s", flush=True)


def tracklets(index, embeddings):
    if embeddings.ndim != 2 or len(index) != len(embeddings) or not np.isfinite(embeddings).all():
        raise ValueError("Crop index and embeddings must align and contain finite vectors")
    groups = defaultdict(list)
    for i, row in enumerate(index):
        groups[row["cam"], row["tid"]].append(i)
    queries, gallery = [], []
    for members in groups.values():
        ordered = sorted(members, key=lambda i: index[i]["frame"])
        area = np.array([index[i]["box"][2] * index[i]["box"][3] for i in ordered])
        queries.append(embeddings[ordered[int(np.argmax(area))]])
        gallery.append(l2n((embeddings[ordered] * (area / area.sum())[:, None]).sum(0)))
    cameras, ids = map(np.array, zip(*groups))
    return np.stack(queries), np.stack(gallery), cameras, ids


def score(method, q, g, params):
    # C5 equations and grids from alt4_matching.py. Neighborhoods use the full gallery,
    # as in the reference. Same-camera tracks are removed when computing metrics.
    if method == "centering":
        center = g.mean(0)
        return l2n(q - center) @ l2n(g - center).T
    if method == "alphaQE":
        scores = q @ g.T
        top = np.argsort(-scores, 1)[:, :params["k"]]
        weights = np.clip(np.take_along_axis(scores, top, 1), 0, None) ** params["alpha"]
        return l2n(q + (g[top] * weights[..., None]).sum(1)) @ g.T
    if method == "DBA":
        scores = g @ g.T
        top = np.argsort(-scores, 1)[:, :params["k"] + 1]
        weights = np.clip(np.take_along_axis(scores, top, 1), 0, None) ** params["alpha"]
        return q @ l2n((g[top] * weights[..., None]).sum(1)).T
    if method == "k-reciprocal":
        from rerank import k_reciprocal

        return -k_reciprocal(q, g, **params)
    return q @ g.T


def metrics(scores, cameras, ids):
    rank1, rank5, aps = [], [], []
    for i, vehicle in enumerate(ids):
        candidates = np.flatnonzero(cameras != cameras[i])
        positives = ids[candidates] == vehicle
        if positives.any():
            hits = positives[np.argsort(-scores[i, candidates])]
            ranks = np.flatnonzero(hits) + 1
            rank1.append(hits[0])
            rank5.append(hits[:5].any())
            aps.append(np.mean(np.arange(1, len(ranks) + 1) / ranks))
    if not aps:
        raise ValueError("No query has a cross-camera positive")
    return dict(R1=float(np.mean(rank1)), R5=float(np.mean(rank5)), mAP=float(np.mean(aps)))


def evaluate(method, data, params):
    q, g, cameras, ids = data
    return metrics(score(method, q, g, params), cameras, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned reference worktree")
    parser.add_argument("--crops", type=Path, required=True, help="exp4a GT crop directory")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["siglip2_b", *REPORTED_MAP, "ft_siglip2b_s134", "ft_clipreid_s134"],
                        default="siglip2_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.model == "siglip2_reid" and (args.dtype != "float32" or args.device not in ("cpu", "cuda")):
        parser.error("siglip2_reid uses --dtype float32 with --device cpu or cuda")
    head = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if head != SOURCE_COMMIT:
        parser.error(f"--source must be checked out at {SOURCE_COMMIT}")
    source = args.source.resolve() / "experiments"
    sys.path.insert(0, str(source))
    indices, index_hashes = {}, {}
    for scenario in SPLITS:
        raw = (args.crops / f"index_{scenario}.json").read_bytes()
        indices[scenario] = json.loads(raw)
        index_hashes[scenario] = hashlib.sha256(raw).hexdigest()
    provenance = dict(model=args.model, dtype=args.dtype, device=args.device, index_sha256=index_hashes)
    if args.model == "siglip2_b":
        provenance["model_revision"] = SIGLIP_REVISION
    elif args.model == "clipreid_pt_c05":
        provenance["model_revision"] = CLIP_REID_REVISION
    elif args.model == "siglip2_reid":
        provenance["model_revision"] = SIGLIP_REID_REVISION
    else:
        weight = source / "weights" / f"{args.model}.pt"
        with weight.open("rb") as file:
            provenance["checkpoint_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    args.cache = args.cache / hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    args.cache.mkdir(parents=True, exist_ok=True)
    encode(args, indices)
    data = {s: tracklets(indices[s], np.load(args.cache / f"{args.model}_{s}.npy")) for s in SPLITS}
    if args.model in REPORTED_MAP:
        reference = {method: {"S05": {"mAP": value}} for method, value in REPORTED_MAP[args.model].items()}
        reference_path = "REPORT.md §9.3.5 (rounded S05 mAP)"
    else:
        reference_path = "results/alt4_matching_S02_S05.json"
        original = json.loads((source / reference_path).read_text())[args.model]
        reference = {method: original[f"C5 {method}"] for method in GRIDS}
    embedding_hashes = {}
    for scenario in SPLITS:
        with (args.cache / f"{args.model}_{scenario}.npy").open("rb") as file:
            embedding_hashes[scenario] = hashlib.file_digest(file, "sha256").hexdigest()
    result = dict(provenance=provenance, reference_commit=head, reference_path=reference_path, platform=platform.platform(),
                  embedding_sha256=embedding_hashes,
                  tracklets={s: len(data[s][0]) for s in SPLITS},
                  crops={s: len(indices[s]) for s in SPLITS}, methods={})
    for method, grid in GRIDS.items():
        params = max(grid, key=lambda p: evaluate(method, data["S02"], p)["mAP"])
        observed = {s: evaluate(method, data[s], params) for s in SPLITS}
        original = reference[method]
        delta = {s: {k: observed[s][k] - original[s][k] for k in original[s]} for s in SPLITS if s in original}
        result["methods"][method] = dict(params=params, observed=observed, original=original, delta=delta)
        print(f"{method}: {observed['S05']} (S02-selected {params})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
