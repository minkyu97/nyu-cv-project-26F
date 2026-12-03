"""Compare literature-inspired post-processing using frozen C5 embeddings."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from evaluate import (METHOD_LABELS, MODEL_LABELS, changed_cases, dba, evaluate,
                      l2n, masked_dba, query_metrics, totals)

HERE = Path(__file__).resolve().parent
MODELS = tuple(MODEL_LABELS)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

# Parameter selection reads S02 only. S05 is opened after selection.json is written.
GRIDS = {
    "cosine": [{}], "DBA": [{}], "DBA_cross_camera": [{}],
    "camera_mean": [dict(strength=s) for s in (0, 0.25, 0.5, 0.75, 1)],
    "camera_mean_DBA_cross_camera": [dict(strength=s) for s in (0, 0.25, 0.5, 0.75, 1)],
    "Cheb_GR": [dict(lam=l, beta=b, rounds=r) for l, b, r in product((1, 2, 3, 4), (0.05, 0.1), (1, 2))],
    "diffusion": [dict(k=k, kq=kq, alpha=a, rounds=25)
                  for k, kq, a in product((5, 10, 25, 50), (5, 25), (0.5, 0.95))],
}
SOURCES = {
    "Cheb_GR": "https://github.com/Jinxi-Yang-WHU/Fast-GCR/tree/a3f67722b7c87fe3c4f1e0b80055b9487875a3ad",
    "camera_mean": "https://github.com/michuanhaohao/AICITY2021_Track2_DMT/tree/50f27363532ae712868ff1ceaf128a3bbec426ac",
    "diffusion": "https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Sebastian_Dual_Embedding_Expansion_for_Vehicle_Re-Identification_CVPRW_2020_paper.pdf",
}


def camera_mean(query, gallery, cameras, strength, query_camera_known=True):
    """Subtract a camera-specific gallery mean; GT identities are never used."""
    query, gallery = query.copy(), gallery.copy()
    if not query_camera_known:
        # An uploaded query may have no camera ID. Use only the global gallery mean.
        query -= strength * gallery.mean(0)
    for camera in np.unique(cameras):
        rows = cameras == camera
        mean = gallery[rows].mean(0)
        if query_camera_known:
            query[rows] -= strength * mean
        gallery[rows] -= strength * mean
    return l2n(query), l2n(gallery)


def cheb_gr(query, gallery, lam, beta, rounds):
    """Cheb-GR symmetric graph update, matching the pinned official function.

    The graph contains all queries and gallery vectors, as in the official code.
    Its adaptive threshold is mean(distance) - lambda * std(distance).
    """
    features = torch.from_numpy(np.concatenate([query, gallery]).astype(np.float64))
    for _ in range(rounds):
        norms = (features * features).sum(1, keepdim=True)
        distance = (-2 * features @ features.T + norms + norms.T).clamp(min=0)
        threshold = (distance.mean(1, keepdim=True) - lam * distance.std(1, keepdim=True)).clamp(
            min=distance.diag().max().item())
        distance[distance > threshold] = torch.inf
        affinity = torch.exp(-distance / beta)
        affinity = 0.5 * (affinity + affinity.T)
        scale = affinity.sum(1).rsqrt()
        graph = scale[:, None] * affinity * scale[None, :]
        features = torch.nn.functional.normalize(graph @ features, dim=1)
    features = features.numpy()
    return features[:len(query)] @ features[len(query):].T


def diffuse(query, gallery, k, kq, alpha, rounds):
    """Gallery graph diffusion using DEx Eqs. 9-10 and a cubic cosine kernel.

    This tests the diffusion component, not the full multi-model DEx pipeline.
    Self edges are removed; a symmetric union graph is used. Query seeds retain
    the top kq nonnegative similarities and are normalized to sum to one.
    """
    similarity = np.clip(gallery @ gallery.T, 0, None) ** 3
    np.fill_diagonal(similarity, 0)
    neighbors = np.argsort(-similarity, axis=1)[:, :min(k, len(gallery) - 1)]
    affinity = np.zeros_like(similarity)
    np.put_along_axis(affinity, neighbors, np.take_along_axis(similarity, neighbors, 1), 1)
    affinity = (affinity + affinity.T) / 2
    scale = 1 / np.sqrt(np.maximum(affinity.sum(1), 1e-12))
    graph = torch.from_numpy(scale[:, None] * affinity * scale[None, :]).to_sparse_coo()
    initial = np.clip(query @ gallery.T, 0, None) ** 3
    neighbors = np.argsort(-initial, axis=1)[:, :min(kq, len(gallery))]
    seeds = np.zeros_like(initial)
    np.put_along_axis(seeds, neighbors, np.take_along_axis(initial, neighbors, 1), 1)
    seeds /= np.maximum(seeds.sum(1, keepdims=True), 1e-12)
    restart = torch.from_numpy(seeds.T.copy())
    scores = restart.clone()
    for _ in range(rounds):
        scores = alpha * torch.sparse.mm(graph, scores) + (1 - alpha) * restart
    return scores.numpy().T


def score(method, query, gallery, cameras, params, dba_params):
    """Return query-gallery scores. Only the evaluator sees vehicle identities."""
    if method not in GRIDS:
        raise ValueError(f"Unknown matching method: {method}")
    if method in ("camera_mean", "camera_mean_DBA_cross_camera"):
        query, gallery = camera_mean(query, gallery, cameras, **params)
    if method == "DBA":
        gallery = dba(gallery, **dba_params)
    if method in ("DBA_cross_camera", "camera_mean_DBA_cross_camera"):
        gallery = masked_dba(gallery, cameras, **dba_params)
    if method == "Cheb_GR":
        return cheb_gr(query, gallery, **params)
    if method == "diffusion":
        return diffuse(query, gallery, **params)
    return query @ gallery.T


def load_pack(packs, model, split):
    """Reject mislabeled or misaligned inputs before selecting or reporting scores."""
    path = packs / f"{model}-fine_tuned-{split}.npz"
    with np.load(path, allow_pickle=False) as pack:
        meta = json.loads(str(pack["metadata"]))
        query, gallery = pack["query"].astype(np.float64), pack["gallery"].astype(np.float64)
    expected = dict(model=model, phase="fine_tuned", split=split)
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Pack metadata does not match {expected}: {path}")
    if (query.ndim != 2 or query.shape != gallery.shape or min(query.shape) == 0
            or len(meta.get("tracklets", [])) != len(query)):
        raise ValueError(f"Query, gallery and tracklets must align: {path}")
    if not np.isfinite(query).all() or not np.isfinite(gallery).all():
        raise ValueError(f"Pack contains nonfinite embeddings: {path}")
    return meta, query, gallery, digest(path)


def create_output(path=None):
    """Keep reruns separate from committed evidence and previous run receipts."""
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        path = Path("cache/runs") / f"matching-{stamp}"
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def paired_interval(tracks, before, after):
    """Bootstrap whole vehicle IDs, preserving correlation across their cameras."""
    ids, groups = np.unique([t["gid"] for t in tracks], return_inverse=True)
    count = np.bincount(groups)
    sampled = np.random.default_rng(0).integers(0, len(ids), (1000, len(ids)))
    intervals = {}
    for key in ("AP", "R1"):
        delta = np.array([float(b[key]) - float(a[key]) for a, b in zip(before, after, strict=True)])
        sums = np.bincount(groups, weights=delta)
        values = sums[sampled].sum(1) / count[sampled].sum(1)
        intervals[key] = np.quantile(values, (0.025, 0.975)).tolist()
    return intervals


def diagnose_neighbors(query, gallery, tracks, selected):
    """Use GT only after retrieval to explain graph contamination and coverage."""
    cameras = np.array([t["cam"] for t in tracks])
    ids = np.array([t["gid"] for t in tracks])
    result = {}
    for label, vectors in (("original", gallery), ("camera_corrected", camera_mean(
            query, gallery, cameras, **selected["camera_mean_DBA_cross_camera"]["best"]["params"])[1])):
        sim = vectors @ vectors.T
        sim[cameras[:, None] == cameras[None, :]] = -np.inf
        top = np.argsort(-sim, axis=1)[:, :5]
        result[f"{label}_cross_camera_top5_purity"] = float(np.mean(ids[top] == ids[:, None]))
    # Inspect first-round Cheb-GR edges, excluding both representations of a tracklet.
    features = torch.from_numpy(np.concatenate([query, gallery]))
    norms = (features * features).sum(1, keepdim=True)
    distance = (-2 * features @ features.T + norms + norms.T).clamp(min=0)
    params = selected["Cheb_GR"]["best"]["params"]
    threshold = (distance.mean(1, keepdim=True) - params["lam"] * distance.std(1, keepdim=True)).clamp(
        min=distance.diag().max().item())
    affinity = torch.exp(-distance / params["beta"])
    affinity[distance > threshold] = 0
    affinity = ((affinity + affinity.T) / 2).numpy()
    track_index = np.tile(np.arange(len(gallery)), 2)
    external = track_index[:, None] != track_index[None, :]
    active = (affinity > 0) & external
    result["Cheb_external_neighbors_mean"] = float(active.sum(1).mean())
    result["Cheb_nodes_without_external_neighbor"] = float(np.mean(active.sum(1) == 0))
    same_id = np.tile(ids, 2)[:, None] == np.tile(ids, 2)[None, :]
    result["Cheb_external_edge_purity"] = float(same_id[active].mean()) if active.any() else None
    # Diffusion spreads along these gallery edges; its query seeds can also be noisy.
    params = selected["diffusion"]["best"]["params"]
    similarity = gallery @ gallery.T
    np.fill_diagonal(similarity, -np.inf)
    top = np.argsort(-similarity, axis=1)[:, :params["k"]]
    result["diffusion_gallery_topk_purity"] = float(np.mean(ids[top] == ids[:, None]))
    similarity = np.clip(query @ gallery.T, 0, None) ** 3
    top = np.argsort(-similarity, axis=1)[:, :params["kq"]]
    weights = np.take_along_axis(similarity, top, axis=1)
    result["diffusion_seed_wrong_identity_weight"] = float(np.mean(
        (weights * (ids[top] != ids[:, None])).sum(1) / np.maximum(weights.sum(1), 1e-12)))
    return result


def log_wandb(out):
    """Upload completed results; usable separately from the evaluation machine."""
    result = json.loads((out / "summary.json").read_text())
    selection = json.loads((out / "selection.json").read_text())
    if (out / "wandb-run.json").exists():
        raise FileExistsError(f"W&B receipt already exists; use its linked run: {out}")
    expected = set(result["protocol"]["models"])
    if set(result["models"]) != expected or set(selection) != expected:
        raise ValueError("Only complete runs with matching S02/S05 model sets can be uploaded")
    if any(set(methods) != set(GRIDS) | {
            "camera_mean_unknown_query_camera", "camera_mean_DBA_cross_camera_unknown_query_camera",
            "diffusion_k5_control"} for methods in result["models"].values()):
        raise ValueError("The run is missing primary comparisons or diagnostic controls")
    import wandb
    rows, sweep = [], []
    for model, methods in result["models"].items():
        for method, row in methods.items():
            kind = "primary" if method in GRIDS else "control"
            rows.append([MODEL_LABELS[model], METHOD_LABELS[method], kind,
                         100 * row["metrics"]["mAP"], 100 * row["metrics"]["R1"],
                         row["median_seconds"], row["changes"]["R1_fixed"], row["changes"]["R1_broken"],
                         json.dumps(row["params"])])
        for method, study in selection[model].items():
            for row in study["candidates"]:
                sweep.append([MODEL_LABELS[model], METHOD_LABELS[method], json.dumps(row["params"]),
                              100 * row["metrics"]["mAP"], 100 * row["metrics"]["R1"]])
    with wandb.init(project=os.getenv("WANDB_PROJECT", "nyu-cv-project-26f"), group="matching",
                    job_type="literature-comparison", name=f"Matching comparison: {out.name}",
                    config=result["protocol"], dir=str(out)) as run:
        run.log({"S05/literature_comparison": wandb.Table(columns=["model", "method", "comparison_kind", "mAP (%)", "Rank-1 (%)",
                  "matching_seconds", "first_matches_fixed", "first_matches_broken", "params"], data=rows),
                 "S02/parameter_selection": wandb.Table(columns=["model", "method", "params", "mAP (%)", "Rank-1 (%)"], data=sweep)})
        for model, methods in result["models"].items():
            for method, row in methods.items():
                for metric in ("mAP", "R1"):
                    run.summary[f"S05/{model}/{method}/{metric}"] = row["metrics"][metric]
        run.summary["comparison_rows"] = len(rows)
        run.summary["S02_candidates"] = len(sweep)
        if (out / "cases.png").exists():
            run.log({"S05/cases": wandb.Image(str(out / "cases.png"))})
        artifact = wandb.Artifact(f"matching-literature-{run.id}", type="evaluation")
        for name in ("summary.json", "selection.json", "README.md", "cases.png"):
            if (out / name).exists():
                artifact.add_file(str(out / name), name=name)
        run.log_artifact(artifact)
        receipt = dict(id=run.id, url=run.url)
    (out / "wandb-run.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["url"], flush=True)


def select_parameters(packs, models):
    """Choose each primary method on S02 without opening any S05 pack."""
    selected = {}
    for model in models:
        meta, query, gallery, pack_hash = load_pack(packs, model, "S02")
        tracks = meta["tracklets"]
        cameras = np.array([t["cam"] for t in tracks])
        dba_params = meta["record"]["methods"]["DBA"]["params"]
        selected[model] = {}
        for method, grid in GRIDS.items():
            candidates = []
            for params in grid:
                similarity = score(method, query, gallery, cameras, params, dba_params)
                assert np.isfinite(similarity).all()
                metrics = evaluate(tracks, query, gallery, dist=-similarity)
                candidates.append(dict(params=params, metrics=metrics))
            best = max(candidates, key=lambda row: row["metrics"]["mAP"])
            selected[model][method] = dict(best=best, candidates=candidates, pack_sha256=pack_hash)
            print(f"S02 {model} {method}: {best}", flush=True)
    return selected


def evaluate_model(packs, model, selected):
    """Apply frozen S02 choices and keep primary results distinct from controls."""
    meta, query, gallery, pack_hash = load_pack(packs, model, "S05")
    tracks = meta["tracklets"]
    cameras = np.array([t["cam"] for t in tracks])
    dba_params = meta["record"]["methods"]["DBA"]["params"]
    raw = query @ gallery.T
    before = query_metrics(tracks, raw)
    expected = meta["record"]["methods"]["none"]["observed"]["S05"]
    assert all(abs(totals(before)[k] - expected[k]) < 1e-8 for k in expected)
    methods, pack_info = {}, dict(S05=pack_hash, source_embedding=meta["source_embedding_sha256"])
    jobs = [(name, name, study["best"]["params"]) for name, study in selected.items()]
    for name in ("camera_mean", "camera_mean_DBA_cross_camera"):
        jobs.append((name + "_unknown_query_camera", name,
                     dict(selected[name]["best"]["params"], query_camera_known=False)))
    # Three S02 model winners use this small neighborhood. Hold it fixed to
    # separate DINO's large-k selection from differences in its representation.
    jobs.append(("diffusion_k5_control", "diffusion", dict(k=5, kq=5, alpha=0.5, rounds=25)))
    for label, method, params in jobs:
        start = perf_counter()
        similarity = score(method, query, gallery, cameras, params, dba_params)
        elapsed = perf_counter() - start
        assert np.isfinite(similarity).all()
        repeated = []
        for _ in range(3):
            start = perf_counter()
            check = score(method, query, gallery, cameras, params, dba_params)
            repeated.append(perf_counter() - start)
            np.testing.assert_allclose(check, similarity, atol=1e-12, rtol=0)
        after = query_metrics(tracks, similarity)
        metrics = totals(after)
        independent = evaluate(tracks, query, gallery, dist=-similarity)
        assert all(abs(metrics[k] - independent[k]) < 1e-12 for k in metrics)
        changes, examples = changed_cases(tracks, before, after, raw, similarity, label)
        per_camera = {cam: totals([r for t, r in zip(tracks, after, strict=True) if t["cam"] == cam])
                      for cam in sorted(set(cameras))}
        cases = [next(e for e in examples if e["kind"] == kind) for kind in
                 dict.fromkeys(e["kind"] for e in examples)]
        methods[label] = dict(params=params, dba_params=dba_params, metrics=metrics,
            seconds=elapsed, repeat_seconds=repeated, median_seconds=float(np.median(repeated)),
            changes=changes, per_camera=per_camera,
            delta_95CI_vs_cosine=paired_interval(tracks, before, after), examples=cases)
        print(f"S05 {model} {label}: {metrics} ({np.median(repeated):.3f}s median)", flush=True)
    return methods, pack_info, diagnose_neighbors(query, gallery, tracks, selected)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, default=Path("cache/packs"))
    parser.add_argument("--out", type=Path, help="fresh output directory; default: cache/runs/matching-<UTC time>")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates")
    if args.log_only:
        if args.out is None:
            parser.error("--log-only requires --out pointing to a completed run")
        log_wandb(args.out)
        return
    torch.set_num_threads(args.threads)
    args.out = create_output(args.out)
    print(f"Run output: {args.out}", flush=True)
    selected = select_parameters(args.packs, args.models)
    (args.out / "selection.json").write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")
    result = dict(protocol=dict(selection="S02 mAP; first candidate wins ties; S05 is read only after selection",
        scoring="S05 GT tracklets; same-camera entries excluded at scoring time", models=args.models,
        frozen_embeddings=True, phase="fine_tuned", float_dtype="float64", cpu_threads=args.threads,
        timing="median of 3 repeats after first pass; all S05 queries; graph/correction/similarity included; extraction/metrics excluded",
        unknown_query_camera="diagnostic with fixed S02-selected strength; global query mean and per-camera gallery means",
        diffusion_k5_control="fixed k=5/kq=5/alpha=0.5; shared-config diagnostic, not the DINO S02 winner",
        cheb_graph="all query and gallery vectors jointly, including own tracklet; transductive",
        diffusion="gallery-only symmetric union kNN, no self edges, cubic kernel, L1 query seeds, 25 iterations",
        runtime=dict(platform=platform.platform(), torch=torch.__version__, numpy=np.__version__),
        sources=SOURCES, script_sha256=digest(Path(__file__)),
        evaluator_sha256=digest(HERE / "evaluate.py")), models={}, packs={})
    for model in args.models:
        methods, pack_info, diagnostics = evaluate_model(args.packs, model, selected[model])
        result["models"][model] = methods
        result["packs"][model] = pack_info
        result.setdefault("neighbor_diagnostics", {})[model] = diagnostics
    # A summary is published only when every selected model has completed.
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
