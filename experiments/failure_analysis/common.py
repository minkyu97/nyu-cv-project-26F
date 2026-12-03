"""Shared definitions: paths, the frozen S05 index and its queries, the registered query protocol, bootstrap resamples,
JSON output.

The system under analysis is the final S05 index (YOLO26x, NMS 0.40, BoT-SORT, fine-tuned SigLIP2-B 384, cross-camera DBA
with k = 3 and alpha = 3, threshold 0.74, GT labels, linking). It is read, never changed. The queries are the 1,779 GT query
crops of experiments/matching_threshold (one per GT tracklet, the crop of its largest GT box), whose embeddings are kept in
cache/queries/S05.npz; reference.py re-creates them with the same code and checks them.

Registered protocol (experiments/matching_threshold, Sections 2.3 and 2.6): scores from vehicle_search.search.score() with
the matching method of the index manifest; the sightings of the query's camera are left out at ranking time; equal scores
keep the index order; a correct sighting carries the query's GT vehicle id in gt_labels.json.
"""
import collections
import json
import os

import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(EXP, "cache")  # query embeddings, reference gallery, copied stage caches (git-ignored)
OUT = os.path.join(EXP, "results")
QUERIES = os.path.join(CACHE, "queries", "S05.npz")
STAGES = os.path.join(CACHE, "stages")  # detections, tracks, tracklets of the index (copies of the vehicle_search stage cache)
MT = os.path.normpath(os.path.join(EXP, "..", "matching_threshold"))
SCENARIO = "S05"
CHECKPOINT_SHA256 = "484a800607b982fcba50b14d67bbbd8fd4ec7c344e9b312a017b65ed38db1ba8"
MATCHING = {"method": "xcam_dba", "params": {"k": 3, "alpha": 3}}
T_DEMO = 0.74  # threshold of the index manifest (the demo index; experiments/matching_threshold, Section 7.5)
T_REG = 0.78  # pre-registered threshold of experiments/matching_threshold (results/selection.json), for reference
SEED_BOOT, BOOT = 0, 1000  # the vehicle resamples of the S05 evaluation of experiments/matching_threshold


def save_json(obj, fname, indent=1):
    path = os.path.join(OUT, fname)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)
    return path


def load_json(fname):
    path = os.path.join(OUT, fname)
    return json.load(open(path)) if os.path.exists(path) else None


def dataset_root():
    from vehicle_search import config

    return config.project_path(config.DEFAULTS["paths"]["dataset"])


def gt_rows(root, cam):
    from vehicle_search import dataset

    return dataset.load_gt(root, SCENARIO, cam)


def check_index(idx):
    """The index must be the frozen final S05 index."""
    man = idx.manifest
    if man["scenarios"] != [SCENARIO] or man["matching"] != MATCHING or man["threshold"] != T_DEMO:
        raise SystemExit(f"not the final S05 index: {man['scenarios']}, {man['matching']}, threshold {man['threshold']}")
    if man["models"]["embedder"].get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise SystemExit("the index was not built with the fine-tuned embedder")
    sel = json.load(open(os.path.join(MT, "results", "selection.json")))
    if sel["matching"] != MATCHING or sel["threshold"]["value"] != T_REG:
        raise SystemExit(f"unexpected pre-registered selection {sel['matching']}, {sel['threshold']}")


def load(index_path, with_scores=True):
    """Index, labels, queries and GT of S05 -> dict. S: registered scores [queries, sightings] (float64)."""
    from vehicle_search import dataset, search
    from vehicle_search.index import load_index

    idx = load_index(index_path)
    check_index(idx)
    labels = json.load(open(os.path.join(index_path, "gt_labels.json")))["labels"]
    root = dataset_root()
    cams = dataset.cameras(root, SCENARIO)
    gt = {c: gt_rows(root, c) for c in cams}
    gt_tracklets = sorted({(c, int(g)) for c in cams for g in np.unique(gt[c][:, 1])})
    Z = np.load(QUERIES)
    D = dict(idx=idx, index_path=os.path.abspath(index_path), root=root, cams=cams, gt=gt,
             G=idx.embeddings, cam=np.array([s["camera"] for s in idx.sightings]),
             sid=np.array([s["sighting_id"] for s in idx.sightings]),
             lab=np.array([labels[s["sighting_id"]] for s in idx.sightings]),
             Q=Z["q_emb"], qcam=Z["q_cam"], qgid=Z["q_gid"], qframe=Z["q_frame"], qbox=Z["q_box"])
    if sorted(zip(D["qcam"].tolist(), D["qgid"].tolist())) != gt_tracklets or len(D["Q"]) != 1779:
        raise SystemExit("the query cache does not hold one query per GT tracklet of S05")
    cams_of = collections.defaultdict(set)
    for c, g in gt_tracklets:
        cams_of[g].add(c)
    D["n_other"] = np.array([len(cams_of[int(g)] - {c}) for c, g in zip(D["qcam"], D["qgid"])])
    D["vehicles"] = np.array(sorted(cams_of))
    D["frame_size"] = {c["camera"]: (c["width"], c["height"]) for c in idx.manifest["cameras"]}
    if with_scores:
        D["S"] = search.score(D["Q"], idx).astype(np.float64)
    return D


def ranking(s, qcam, cam):
    """Rows of the other cameras by decreasing score; equal scores keep the index order."""
    v = np.flatnonzero(cam != qcam)
    return v[np.argsort(-s[v], kind="stable")]


def top1_errors(D):
    """Present queries (a correct sighting in another camera) whose first-ranked sighting is not correct -> sorted indices."""
    out = []
    for i in range(len(D["Q"])):
        o = ranking(D["S"][i], D["qcam"][i], D["cam"])
        pos = D["lab"][o] == D["qgid"][i]
        if pos.any() and not pos[0]:
            out.append(i)
    return np.array(out, int)


def bootstrap_weights(D):
    """[BOOT, queries]: the number of draws of each query's vehicle in each resample of the S05 vehicles."""
    v = D["vehicles"]
    counts = np.random.default_rng(SEED_BOOT).multinomial(len(v), np.full(len(v), 1.0 / len(v)), size=BOOT).astype(np.float64)
    pos = {int(x): i for i, x in enumerate(v)}
    return counts[:, [pos[int(g)] for g in D["qgid"]]]


def share_ci(mask, W, among=None):
    """Share of the queries in `mask` among the queries in `among` (default: all), with its 95 % interval over the vehicle
    resamples W -> dict(n, of, share, ci)."""
    mask = np.asarray(mask, bool)
    among = np.ones(len(mask), bool) if among is None else np.asarray(among, bool)
    n, of = int((mask & among).sum()), int(among.sum())
    num, den = W[:, mask & among].sum(1), W[:, among].sum(1)
    vals = num[den > 0] / den[den > 0]
    return dict(n=n, of=of, share=n / of if of else None,
                ci=[float(x) for x in np.percentile(vals, [2.5, 97.5])] if len(vals) else None)


def mean_ci(x, W):
    """Mean of per-query values x with its 95 % interval over the vehicle resamples."""
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), ci=[float(v) for v in np.percentile(W @ x / W.sum(1), [2.5, 97.5])])


def diff_ci(a, b, W):
    d = np.asarray(a, float) - np.asarray(b, float)
    r = mean_ci(d, W)
    return dict(diff=r["mean"], ci=r["ci"], significant=bool(r["ci"][0] > 0 or r["ci"][1] < 0))


def to_columns(records):
    """[{key: value or {sub: value}}] -> {key or key/sub: [values]} (None where a record lacks the key), to keep the
    per-query files small."""
    keys = []
    for r in records:
        for k, v in r.items():
            for kk in ([f"{k}/{s}" for s in v] if isinstance(v, dict) else [k]):
                if kk not in keys:
                    keys.append(kk)

    def get(r, kk):
        k, _, s = kk.partition("/")
        v = r.get(k)
        return v.get(s) if s and isinstance(v, dict) else (None if s else v)
    return {kk: [get(r, kk) for r in records] for kk in keys}


def from_columns(cols):
    """The inverse of to_columns: -> [{key: value or {sub: value}}]."""
    n = len(next(iter(cols.values())))
    out = [{} for _ in range(n)]
    for kk, vals in cols.items():
        k, _, s = kk.partition("/")
        for r, v in zip(out, vals):
            if s:
                r.setdefault(k, {})[s] = v
            else:
                r[k] = v
    return out
