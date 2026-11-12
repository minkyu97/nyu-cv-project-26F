"""Evaluate complementary embeddings and a cross-camera gallery density penalty."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import GRIDS, SPLITS, evaluate, k_reciprocal, l2n, tracklet_features
from reproduce import crop_sha256, embedding_cache_key, sha256


def read_features(report, cache, indices, index_hashes, crop_hashes):
    provenance = report["provenance"]
    model = provenance["model"]
    if provenance.get("crop_sha256") is None:
        raise ValueError(f"{model}: generate a manifest with the current runner to record crop checksums")
    if provenance["index_sha256"] != index_hashes or provenance["crop_sha256"] != crop_hashes:
        raise ValueError(f"{model}: manifest does not match the current crops and index")
    folder = cache / embedding_cache_key(provenance)
    features = {}
    for scene in SPLITS:
        file = folder / f"{model}_{scene}.npy"
        if sha256(file) != report["embedding_sha256"][scene]:
            raise ValueError(f"{model} {scene}: embedding checksum mismatch")
        features[scene] = tracklet_features(indices[scene], np.load(file, allow_pickle=False))
    return model, features


def center(query, gallery):
    mean = gallery.mean(0)
    return l2n(query - mean), l2n(gallery - mean)


def fuse(left, right, left_weight):
    # With unit input vectors, the cosine of this concatenation is the weighted sum of cosines.
    return np.concatenate([np.sqrt(left_weight) * left, np.sqrt(1 - left_weight) * right], axis=1)


def gallery_density(gallery, cameras, k):
    scores = gallery @ gallery.T
    eligible = cameras[:, None] != cameras[None, :]
    scores[~eligible] = -np.inf
    k = min(k, len(gallery))
    closest = np.partition(scores, len(gallery) - k, axis=1)[:, -k:]
    count = np.minimum(eligible.sum(1), k)
    return np.where(np.isfinite(closest), closest, 0).sum(1) / np.maximum(count, 1)


def select(score, options):
    trials = [dict(params=params, metrics=score("S02", **params)) for params in options]
    best = max(trials, key=lambda trial: trial["metrics"]["mAP"])
    return dict(selected=best["params"], S02=best["metrics"], S05=score("S05", **best["params"]), trials=trials)


def compare(features):
    tracklets = {scene: next(iter(features.values()))[scene][0] for scene in SPLITS}
    raw = {model: {scene: rows[1:] for scene, rows in splits.items()} for model, splits in features.items()}
    centered = {model: {scene: center(*pair) for scene, pair in splits.items()} for model, splits in raw.items()}
    cameras = {scene: np.array([row["cam"] for row in tracks]) for scene, tracks in tracklets.items()}
    singles = {
        model: {name: {scene: evaluate(tracklets[scene], *vectors[model][scene]) for scene in SPLITS}
                for name, vectors in (("cosine", raw), ("centering", centered))}
        for model in raw
    }

    def fused_features(scene, left, right, left_weight, centering):
        vectors = centered if centering else raw
        return [fuse(a, b, left_weight) for a, b in zip(vectors[left][scene], vectors[right][scene])]

    def score_fusion(scene, **params):
        return evaluate(tracklets[scene], *fused_features(scene, **params))

    def score_density(scene, model, k, strength):
        query, gallery = centered[model][scene]
        scores = query @ gallery.T - strength * gallery_density(gallery, cameras[scene], k)
        return evaluate(tracklets[scene], query, gallery, dist=-scores)

    options = [dict(left=a, right=b, left_weight=weight, centering=use_center)
               for a, b in itertools.combinations(raw, 2) for weight in (0.10, 0.25, 0.50, 0.75, 0.90)
               for use_center in (True, False)]
    fusion = select(score_fusion, options)
    density = select(score_density, [dict(model=model, k=k, strength=strength)
                                     for model in raw for k in (5, 10, 20) for strength in (0.25, 0.50)])

    def score_rerank(scene, **params):
        query, gallery = fused_features(scene, **fusion["selected"])
        dist = k_reciprocal(query, gallery, **params)
        return evaluate(tracklets[scene], query, gallery, dist=dist)

    return dict(single_models=singles, weighted_fusion=fusion, gallery_density=density,
                fusion_rerank=select(score_rerank, GRIDS["k-reciprocal"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("cache/crops_gt"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--reports", nargs="+", type=Path, required=True, help="Per-model run JSONs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = {scene: args.crops / f"index_{scene}.json" for scene in SPLITS}
    indices = {scene: json.loads(path.read_text()) for scene, path in files.items()}
    index_hashes = {scene: sha256(path) for scene, path in files.items()}
    crop_hashes = {scene: crop_sha256(args.crops, rows) for scene, rows in indices.items()}
    reports = [json.loads(path.read_text()) for path in args.reports]
    models = [report["provenance"]["model"] for report in reports]
    if len(models) < 2 or len(set(models)) != len(models):
        parser.error("Provide reports for at least two distinct models")
    features = dict(read_features(report, args.cache, indices, index_hashes, crop_hashes) for report in reports)
    here = Path(__file__).resolve().parent
    provenance = dict(fusion_sha256=sha256(here / "fusion.py"), evaluator_sha256=sha256(here / "evaluate.py"),
                      lock_sha256=sha256(here / "uv.lock"), index_sha256=index_hashes, crop_sha256=crop_hashes,
                      report_sha256={model: sha256(path) for model, path in zip(models, args.reports)},
                      embedding_sha256={model: report["embedding_sha256"] for model, report in zip(models, reports)})
    result = dict(provenance=provenance, crops={scene: len(rows) for scene, rows in indices.items()},
                  tracklets={scene: len(features[models[0]][scene][0]) for scene in SPLITS}, **compare(features))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
