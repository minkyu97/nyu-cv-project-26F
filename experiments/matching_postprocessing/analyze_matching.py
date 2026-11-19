"""Explain C5 ranking changes using frozen CityFlow embeddings and S02-only tuning."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluate import SPLITS, dba, evaluate, k_reciprocal, l2n, qe, tracklet_features

MODELS = ("siglip2_b", "clipreid_pt_c05", "siglip2_b_384", "dinov3_b")
METHODS = ("none", "centering", "alphaQE", "DBA", "k-reciprocal")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(runs, indices, out):
    """Keep small query/gallery arrays with hashes tying them to the recorded runs."""
    for model in MODELS:
        for phase in ("baseline", "fine_tuned"):
            record = json.loads((runs / model / f"{phase}.json").read_text())
            for split in SPLITS:
                index_path = indices / f"index_{split}.json"
                assert digest(index_path) == record["provenance"]["index_sha256"][split]
                index = json.loads(index_path.read_text())
                name = record["provenance"]["model"]
                paths = list((runs / model / "embeddings").glob(f"*/{name}_{split}.npy"))
                paths = [p for p in paths if digest(p) == record["embedding_sha256"][split]]
                if len(paths) != 1:
                    raise ValueError(f"Expected one matching embedding file for {model}/{phase}/{split}")
                tracklets, query, gallery = tracklet_features(index, np.load(paths[0]))
                grouped = defaultdict(list)
                for row in index:
                    grouped[row["cam"], row["tid"]].append(row)
                representatives = [max(grouped[t["cam"], t["gid"]], key=lambda r: r["box"][2] * r["box"][3])
                                   for t in tracklets]
                metadata = dict(model=model, phase=phase, split=split, tracklets=tracklets,
                                representatives=representatives, record=record,
                                source_embedding_sha256=record["embedding_sha256"][split])
                path = out / f"{model}-{phase}-{split}.npz"
                np.savez_compressed(path, query=query, gallery=gallery, metadata=json.dumps(metadata))
                print(f"Packed {path.name}", flush=True)


def scores(method, query, gallery, params):
    if method == "centering":
        mean = gallery.mean(0)
        return l2n(query - mean) @ l2n(gallery - mean).T
    if method == "alphaQE":
        return qe(query, gallery, **params) @ gallery.T
    if method == "DBA":
        return query @ dba(gallery, **params).T
    if method == "k-reciprocal":
        return -k_reciprocal(query, gallery, **params)
    return query @ gallery.T


def query_metrics(tracklets, similarity):
    gids = np.array([t["gid"] for t in tracklets])
    cameras = np.array([t["cam"] for t in tracklets])
    details = []
    for i, track in enumerate(tracklets):
        valid = np.flatnonzero(cameras != cameras[i])
        rank = valid[np.argsort(-similarity[i, valid])]
        hits = gids[rank] == gids[i]
        assert hits.any()
        positions = np.flatnonzero(hits) + 1
        details.append(dict(query=i, gid=track["gid"], cam=track["cam"], R1=bool(hits[0]),
                            R5=bool(hits[:5].any()), AP=float(np.mean(np.arange(1, len(positions) + 1) / positions)),
                            first_positive_rank=int(positions[0]), top5=rank[:5].tolist()))
    return details


def totals(details):
    return {key: float(np.mean([d[field] for d in details])) for key, field in
            (("R1", "R1"), ("R5", "R5"), ("mAP", "AP"))}


def masked_qe(query, gallery, cameras, k, alpha, mode):
    similarity = query @ gallery.T
    if mode == "no_self":
        np.fill_diagonal(similarity, -np.inf)
    else:
        similarity[cameras[:, None] == cameras[None]] = -np.inf
    top = np.argsort(-similarity, axis=1)[:, :k]
    weights = np.clip(np.take_along_axis(similarity, top, axis=1), 0, None) ** alpha
    return l2n(query + (gallery[top] * weights[..., None]).sum(1))


def masked_dba(gallery, cameras, k, alpha):
    similarity = gallery @ gallery.T
    similarity[cameras[:, None] == cameras[None]] = -np.inf
    top = np.argsort(-similarity, axis=1)[:, :k]
    top = np.c_[np.arange(len(gallery)), top]
    weights = np.clip(np.take_along_axis(gallery @ gallery.T, top, axis=1), 0, None) ** alpha
    return l2n((gallery[top] * weights[..., None]).sum(1))


def changed_cases(tracklets, before, after, old_scores, new_scores, name):
    changes = [dict(query=i, AP_delta=b["AP"] - a["AP"], before=a, after=b)
               for i, (a, b) in enumerate(zip(before, after, strict=True))]
    groups = {"R1_fixed": [r for r in changes if not r["before"]["R1"] and r["after"]["R1"]],
              "R1_broken": [r for r in changes if r["before"]["R1"] and not r["after"]["R1"]],
              "AP_up_R1_down": [r for r in changes if r["AP_delta"] > 0 and r["before"]["R1"] and not r["after"]["R1"]]}
    examples = []
    for kind, rows in groups.items():
        for row in sorted(rows, key=lambda r: abs(r["AP_delta"]), reverse=True)[:3]:
            i = row["query"]
            sample = dict(method=name, kind=kind, **row)
            for phase, matrix, detail in (("before", old_scores, row["before"]), ("after", new_scores, row["after"])):
                sample[phase] = dict(detail, candidates=[dict(index=j, **tracklets[j], score=float(matrix[i, j]))
                                                       for j in detail["top5"]])
            examples.append(sample)
    return {key: len(value) for key, value in groups.items()}, examples


def neighborhood(query, gallery, tracklets, params):
    gids = np.array([t["gid"] for t in tracklets])
    cams = np.array([t["cam"] for t in tracklets])
    similarity = gallery @ gallery.T
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argsort(-similarity, axis=1)[:, :20]
    result = dict(gallery_mean_norm=float(np.linalg.norm(gallery.mean(0))))
    for k in (2, 5, 10, 20):
        top = neighbors[:, :k]
        result[f"gallery_neighbor_id_purity@{k}"] = float(np.mean(gids[top] == gids[:, None]))
        result[f"gallery_neighbor_same_camera@{k}"] = float(np.mean(cams[top] == cams[:, None]))
    similarities = query @ gallery.T
    top = np.argsort(-similarities, axis=1)[:, :params["k"]]
    result["QE_own_gallery_in_topk"] = float(np.mean(np.any(top == np.arange(len(query))[:, None], axis=1)))
    result["QE_neighbor_id_purity"] = float(np.mean(gids[top] == gids[:, None]))
    result["QE_neighbor_same_camera"] = float(np.mean(cams[top] == cams[:, None]))
    return result


def neighbor_controls(packs, model, phase):
    with np.load(packs / f"{model}-{phase}-S05.npz", allow_pickle=False) as packed:
        meta = json.loads(str(packed["metadata"]))
        query, gallery = packed["query"], packed["gallery"]
    tracks = meta["tracklets"]
    gids, cams = (np.array([t[key] for t in tracks]) for key in ("gid", "cam"))
    params = meta["record"]["methods"]["DBA"]["params"]
    similarity = gallery @ gallery.T
    top = np.argsort(-similarity, axis=1)[:, :params["k"] + 1]
    weights = np.clip(np.take_along_axis(similarity, top, axis=1), 0, None) ** params["alpha"]
    same_id = gids[top] == gids[:, None]
    wrong_weight = (weights * ~same_id).sum(1) / weights.sum(1)
    # An oracle diagnostic uses GT to remove imposter neighbors after retrieval.
    # It is an explanatory control and cannot be deployed without GT identities.
    clean = l2n((gallery[top] * (weights * same_id)[..., None]).sum(1))
    raw = query @ gallery.T
    adjusted = query @ dba(gallery, **params).T
    before, after = query_metrics(tracks, raw), query_metrics(tracks, adjusted)
    cross_similarity = query @ masked_dba(gallery, cams, **params).T
    cross_details = query_metrics(tracks, cross_similarity)
    cross_changes, _ = changed_cases(tracks, after, cross_details, adjusted, cross_similarity, "DBA_cross_camera")
    cross_rank = similarity.copy()
    cross_rank[cams[:, None] == cams[None]] = -np.inf
    cross_top = np.argsort(-cross_rank, axis=1)[:, :params["k"]]
    no_self = similarity.copy()
    np.fill_diagonal(no_self, -np.inf)
    unrestricted_top = np.argsort(-no_self, axis=1)[:, :params["k"]]
    examples = []
    for kind, rows in (("R1_fixed", [i for i in range(len(tracks)) if not before[i]["R1"] and after[i]["R1"]]),
                       ("R1_broken", [i for i in range(len(tracks)) if before[i]["R1"] and not after[i]["R1"]])):
        for i in sorted(rows, key=lambda j: abs(after[j]["AP"] - before[j]["AP"]), reverse=True)[:3]:
            candidates = sorted(set(before[i]["top5"] + after[i]["top5"]))
            examples.append(dict(kind=kind, query=i, gid=int(gids[i]), cam=str(cams[i]),
                query_path=meta["representatives"][i]["path"], before=before[i], after=after[i],
                candidates=[dict(index=j, gid=int(gids[j]), cam=str(cams[j]),
                                 path=meta["representatives"][j]["path"], wrong_neighbor_weight=float(wrong_weight[j]),
                                 neighbors=[dict(index=int(n), gid=int(gids[n]), cam=str(cams[n]), weight=float(w))
                                            for n, w in zip(top[j], weights[j] / weights[j].sum(), strict=True)])
                            for j in candidates]))
    positives = (gids[:, None] == gids[None]) & (cams[:, None] != cams[None])
    negatives = (gids[:, None] != gids[None]) & (cams[:, None] != cams[None])
    return dict(DBA_oracle_gt_filtered_metrics=evaluate(tracks, query, clean),
                DBA_mean_wrong_neighbor_weight=float(wrong_weight.mean()),
                DBA_neighbor_purity=float(np.mean(gids[unrestricted_top] == gids[:, None])),
                DBA_cross_camera_neighbor_purity=float(np.mean(gids[cross_top] == gids[:, None])),
                DBA_cross_camera_changes_vs_DBA=cross_changes,
                positive_cosine_mean=float(raw[positives].mean()), negative_cosine_mean=float(raw[negatives].mean()),
                DBA_candidate_examples=examples)


def audit_one(packs, model, phase):
    splits, reference = {}, None
    for split in SPLITS:
        with np.load(packs / f"{model}-{phase}-{split}.npz", allow_pickle=False) as packed:
            meta = json.loads(str(packed["metadata"]))
            splits[split] = (meta["tracklets"], packed["query"], packed["gallery"])
            reference = meta["record"]
    tracklets, query, gallery = splits["S05"]
    raw = query @ gallery.T
    original = query_metrics(tracklets, raw)
    result = dict(model=model, phase=phase, methods={}, ablations={}, sweeps={}, cases=[],
                  source_embeddings=reference["embedding_sha256"], packs_sha256={
                      split: digest(packs / f"{model}-{phase}-{split}.npz") for split in SPLITS})
    counts = [len(t) for t, _, _ in splits.values()]
    assert counts == [450, 1779], counts
    result["neighborhood"] = neighborhood(query, gallery, tracklets, reference["methods"]["alphaQE"]["params"])
    result["controls"] = neighbor_controls(packs, model, phase)
    for method in METHODS:
        params = reference["methods"][method]["params"]
        similarity = scores(method, query, gallery, params)
        per_query = query_metrics(tracklets, similarity)
        observed = totals(per_query)
        expected = reference["methods"][method]["observed"]["S05"]
        assert all(abs(observed[key] - expected[key]) < 1e-8 for key in observed), (model, phase, method, observed, expected)
        # Independent evaluator verifies the per-query calculations used for the explanations.
        independently = evaluate(tracklets, query, gallery, dist=-similarity)
        assert all(abs(observed[key] - independently[key]) < 1e-12 for key in observed)
        changes, examples = changed_cases(tracklets, original, per_query, raw, similarity, method)
        result["methods"][method] = dict(metrics=observed, params=params, **changes,
            AP_improved=sum(b["AP"] > a["AP"] + 1e-8 for a, b in zip(original, per_query, strict=True)),
            AP_worse=sum(b["AP"] < a["AP"] - 1e-8 for a, b in zip(original, per_query, strict=True)))
        result["cases"].extend(examples)
    for split, (tracks, q, g) in splits.items():
        cams = np.array([t["cam"] for t in tracks])
        params = reference["methods"]["alphaQE"]["params"]
        candidates = {"QE_no_self": (masked_qe(q, g, cams, **params, mode="no_self"), g),
                      "QE_cross_camera": (masked_qe(q, g, cams, **params, mode="cross_camera"), g),
                      "DBA_cross_camera": (q, masked_dba(g, cams, **reference["methods"]["DBA"]["params"]))}
        for name, (new_q, new_g) in candidates.items():
            result["ablations"].setdefault(name, {})[split] = evaluate(tracks, new_q, new_g)
    # Changing only the number of neighbors tests whether expanding farther drifts to other IDs.
    # Each blend weight is also chosen once on S02.
    for method in ("alphaQE", "DBA"):
        candidates = []
        for k in (1, 2, 3, 5, 10, 20):
            params = dict(k=k, alpha=3)
            for strength in (0.25, 0.5, 1.0):
                scores_by_split = {}
                for split, (tracks, q, g) in splits.items():
                    if method == "alphaQE":
                        expanded = qe(q, g, **params)
                        new_q, new_g = l2n((1 - strength) * q + strength * expanded), g
                    else:
                        expanded = dba(g, **params)
                        new_q, new_g = q, l2n((1 - strength) * g + strength * expanded)
                    scores_by_split[split] = evaluate(tracks, new_q, new_g)
                candidates.append(dict(k=k, alpha=3, strength=strength, metrics=scores_by_split))
        result["sweeps"][method] = dict(candidates=candidates,
            selected_S02_mAP=max(candidates, key=lambda c: c["metrics"]["S02"]["mAP"]),
            selected_S02_R1=max(candidates, key=lambda c: (c["metrics"]["S02"]["R1"], c["metrics"]["S02"]["mAP"])))
    return result


def log_wandb(out):
    import wandb

    methods, ablations, sweeps = [], [], []
    for model in MODELS:
        for phase in ("baseline", "fine_tuned"):
            result = json.loads((out / f"{model}-{phase}.json").read_text())
            for name, row in result["methods"].items():
                methods.append([model, phase, name, *(row["metrics"][k] for k in ("R1", "R5", "mAP")),
                                row["R1_fixed"], row["R1_broken"]])
            for name, row in result["ablations"].items():
                ablations.append([model, phase, name, *(row["S05"][k] for k in ("R1", "R5", "mAP"))])
            for name, grid in result["sweeps"].items():
                for row in grid["candidates"]:
                    sweeps.append([model, phase, name, row["k"], row["strength"],
                                   *(row["metrics"]["S02"][k] for k in ("R1", "R5", "mAP")),
                                   *(row["metrics"]["S05"][k] for k in ("R1", "R5", "mAP"))])
    config = dict(frozen_embeddings=True, parameter_selection="S02", scoring="S05 GT tracklets",
                  audit_sha256=digest(Path(__file__)), models=list(MODELS))
    with wandb.init(project=os.getenv("WANDB_PROJECT", "nyu-cv-project-26f"), group="matching",
                    job_type="ranking-analysis", name="Matching mechanisms, November 19", config=config) as run:
        run.log({
            "S05/method_comparison": wandb.Table(columns=["model", "phase", "method", "Rank-1", "Recall@5",
                                                        "mAP", "first_matches_fixed", "first_matches_broken"], data=methods),
            "S05/neighbor_controls": wandb.Table(columns=["model", "phase", "method", "Rank-1", "Recall@5", "mAP"], data=ablations),
            "S02_selected/parameter_sweep": wandb.Table(columns=["model", "phase", "method", "k", "strength",
                "S02 Rank-1", "S02 Recall@5", "S02 mAP", "S05 Rank-1", "S05 Recall@5", "S05 mAP"], data=sweeps),
        })
        image = out / "retrieval-cases.png"
        if image.exists():
            run.log({"S05/retrieval_examples": wandb.Image(str(image))})
        run.summary["method_comparisons"] = len(methods)
        run.summary["parameter_combinations"] = len(sweeps)
        (out / "wandb-run.json").write_text(json.dumps(dict(id=run.id, url=run.url), indent=2) + "\n")
        print(run.url, flush=True)


def summarize(out, destination):
    summary = {}
    for model in MODELS:
        for phase in ("baseline", "fine_tuned"):
            result = json.loads((out / f"{model}-{phase}.json").read_text())
            controls = {k: v for k, v in result["controls"].items() if k != "DBA_candidate_examples"}
            summary[f"{model}-{phase}"] = {key: result[key] for key in
                ("source_embeddings", "packs_sha256", "methods", "neighborhood", "ablations")}
            summary[f"{model}-{phase}"]["controls"] = controls
            summary[f"{model}-{phase}"]["S02_selected"] = {
                method: {criterion: grid[criterion] for criterion in ("selected_S02_mAP", "selected_S02_R1")}
                for method, grid in result["sweeps"].items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepare", type=Path, help="original Torch run directory")
    parser.add_argument("--indices", type=Path, help="crop index directory for packing")
    parser.add_argument("--wandb", action="store_true", help="record the completed analysis in W&B")
    parser.add_argument("--summary", type=Path, help="write a compact result record for review")
    args = parser.parse_args()
    if args.prepare:
        if not args.indices:
            parser.error("--prepare requires --indices")
        args.packs.mkdir(parents=True, exist_ok=True)
        prepare(args.prepare, args.indices, args.packs)
        return
    if not args.out:
        parser.error("evaluation requires --out")
    args.out.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        for phase in ("baseline", "fine_tuned"):
            output = args.out / f"{model}-{phase}.json"
            start = perf_counter()
            result = audit_one(args.packs, model, phase)
            result["elapsed_seconds"] = perf_counter() - start
            output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"DONE {model} {phase} {result['elapsed_seconds']:.1f}s", flush=True)
    if args.wandb:
        log_wandb(args.out)
    if args.summary:
        summarize(args.out, args.summary)


if __name__ == "__main__":
    main()
