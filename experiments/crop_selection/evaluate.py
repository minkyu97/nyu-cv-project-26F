"""Evaluate crop selection x number of crops x aggregation (x background removal) for tracklet embeddings.

Tracklet = the candidate crops of one vehicle in one camera (extract_crops.py). Two protocols, both excluding the query's
own camera from the gallery, metrics Rank-1 / Rank-5 (share of queries with a correct match in the first 1 / 5) / mAP:
  img : photo search. Query = the tracklet's largest-box crop (one image); gallery = tracklets of the other cameras.
  trk : cross-camera linking. Query and gallery are tracklet representations built the same way.

Selection (K of the candidate crops)
  uniform      evenly spaced in time (K = 1: the middle crop)
  largest      largest boxes first
  quality      highest quality first; quality = area x (0.3 if truncated) x sqrt(sharpness / max sharpness of the tracklet)
  untruncated  evenly spaced among crops not touching the image border (all crops if none is left)
Aggregation of the K crop embeddings
  mean, area (box-area weighted mean), quality (quality-weighted mean),
  trimmed (mean after dropping the floor(30 %) of crops least similar to the mean of the selected crops; a softmax
  weighting by that similarity was dropped because the within-tracklet similarity range, 0.02-0.11 on S02, left its
  weights almost uniform),
  max (no aggregation: the score is the maximum similarity over the K crops; over K x K pairs in protocol trk)

Uncertainty: 1000 cluster-bootstrap resamples of the vehicles. A vehicle contributes one query per camera it appears in,
and these queries are not independent, so vehicles are drawn with replacement and each query is weighted by the number of
times its vehicle was drawn. The resamples are shared across configurations, so differences are paired; 95 % intervals
of mAP / R1 and of mAP differences. Selection rule (validation scenario only): among configurations whose mAP is
not significantly below the best one (paired difference interval includes 0), prefer one stored vector per tracklet (any
aggregation but max), then the fewest crops, then the simplest selection and aggregation (order of the lists above).

  .venv/bin/python evaluate.py --folder crops_gt --seg-folder crops_gt_seg      # -> results/eval_crops_gt.json
  .venv/bin/python evaluate.py --folder crops_yolo --seg-folder crops_yolo_seg --query-folder crops_gt --configs-from results/eval_crops_gt.json

Precision check (--precision-check): the PyTorch models run in fp16. This mode compares the default embeddings with those
of `embed.py --fp32` (cache/emb/<folder>_fp32): cosine similarity per crop, and the mAP of every configuration in both
protocols and both scenarios with either set of embeddings.

  .venv/bin/python evaluate.py --folder crops_gt --precision-check              # -> results/precision_check_crops_gt.json
"""
import argparse
import collections
import itertools
import json
import os

import numpy as np
import torch

import embedders
from common import CACHE, OUT, save_json

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--folder", default="crops_gt", help="gallery crop folder")
ap.add_argument("--seg-folder", default="crops_gt_seg", help="background-removed copy of --folder")
ap.add_argument("--query-folder", default=None, help="folder of the query crops (default: --folder). Part 2: crops_gt")
ap.add_argument("--val", default="S02")
ap.add_argument("--test", default="S05")
ap.add_argument("--models", nargs="+", default=list(embedders.MODELS))
ap.add_argument("--configs-from", default=None, help="Part 2: evaluate only the configurations named in this result file, on --test")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--precision-check", action="store_true", help="compare the default embeddings with those of embed.py --fp32")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

SELECTIONS = ("uniform", "untruncated", "largest", "quality")  # in order of simplicity
AGGREGATIONS = ("mean", "area", "quality", "trimmed", "max")
KS = (1, 3, 5, 10, 20, 30)
DEFAULT = ("uniform", 5, "area")  # baseline: 5 evenly spaced crops, area-weighted mean
SIMPLE = {s: i for i, s in enumerate(SELECTIONS)} | {a: i for i, a in enumerate(AGGREGATIONS)}


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
class Split:
    """Tracklets of one scenario: candidate crop embeddings with their area / truncation / quality, and query crops."""

    def __init__(self, folder, scen, model, query_folder=None, emb_suffix=""):
        index = json.load(open(os.path.join(CACHE, folder, f"index_{scen}.json")))
        E = l2n(np.load(os.path.join(CACHE, "emb", folder + emb_suffix, f"{model}_{scen}.npy")).astype(np.float32))  # renormalise after float16
        groups = collections.defaultdict(list)
        for i, r in enumerate(index):
            if r["role"] == "pool":
                groups[(r["cam"], r["tid"])].append(i)
        self.keys = sorted(groups)
        self.cam = np.array([k[0] for k in self.keys])
        self.gid = np.array([index[groups[k][0]]["gid"] for k in self.keys])
        self.E, self.area, self.trunc, self.q = [], [], [], []
        for k in self.keys:
            idx = sorted(groups[k], key=lambda i: index[i]["frame"])
            area = np.array([index[i]["area"] for i in idx])
            trunc = np.array([index[i]["truncated"] for i in idx])
            sh = np.array([index[i]["sharpness"] for i in idx])
            self.E.append(E[idx])
            self.area.append(area)
            self.trunc.append(trunc)
            self.q.append(area * np.where(trunc, 0.3, 1.0) * np.sqrt(sh / max(sh.max(), 1e-6)))
        qf = query_folder or folder
        qindex = json.load(open(os.path.join(CACHE, qf, f"index_{scen}.json")))
        QE = l2n(np.load(os.path.join(CACHE, "emb", qf + emb_suffix, f"{model}_{scen}.npy")).astype(np.float32))
        qrows = [(r["cam"], r["gid"], i) for i, r in enumerate(qindex) if r["role"] == "query"]
        self.qcam = np.array([c for c, _, _ in qrows])
        self.qgid = np.array([g for _, g, _ in qrows])
        self.Q = QE[[i for _, _, i in qrows]]


def select(sp, t, sel, k):
    n = len(sp.E[t])
    if k >= n:
        return np.arange(n)
    if sel == "uniform":
        return ((np.arange(k) + 0.5) * n / k).astype(int)
    if sel == "untruncated":
        ok = np.where(~sp.trunc[t])[0]
        if len(ok) == 0:
            ok = np.arange(n)
        return ok if k >= len(ok) else ok[((np.arange(k) + 0.5) * len(ok) / k).astype(int)]
    if sel == "largest":
        return np.argsort(-sp.area[t], kind="stable")[:k]
    if sel == "quality":
        return np.argsort(-sp.q[t], kind="stable")[:k]
    raise ValueError(sel)


def represent(sp, sel, k, agg):
    """-> (vectors (M, D), owner tracklet of each vector). One vector per tracklet, except for max (K vectors)."""
    vecs, owner = [], []
    for t in range(len(sp.keys)):
        s = select(sp, t, sel, k)
        E = sp.E[t][s]
        if agg == "max":
            vecs.append(np.stack([l2n(e.astype(np.float64)) for e in E]))  # same arithmetic as the aggregated paths (float64, row by row)
            owner += [t] * len(s)
            continue
        if agg == "mean":
            w = np.ones(len(s))
        elif agg == "area":
            w = sp.area[t][s]
        elif agg == "quality":
            w = sp.q[t][s] + 1e-9
        elif agg == "trimmed":  # drop the floor(30 %) of crops least similar to the mean of the selected crops
            sim = E @ l2n(E.mean(0))
            w = np.zeros(len(s))
            w[np.argsort(-sim, kind="stable")[:len(s) - int(0.3 * len(s))]] = 1.0
        vecs.append(l2n((E * (w / w.sum())[:, None]).sum(0))[None])
        owner.append(t)
    return np.concatenate(vecs).astype(np.float32), np.array(owner)


def scores(Qv, qown, Gv, gown, nq, ng, chunk=4096):
    """Max over the vectors of each query (rows) and each gallery tracklet (columns) -> (nq, ng). Computed in chunks of
    query vectors, so the max aggregation with K = 30 (about 5e4 x 5e4 similarities on S05) fits in GPU memory."""
    G = torch.from_numpy(Gv).to(dev)
    go = torch.from_numpy(gown).to(dev)
    out = torch.full((nq, ng), -2.0, device=dev)
    for i in range(0, len(Qv), chunk):
        S = torch.from_numpy(Qv[i:i + chunk]).to(dev) @ G.T
        if len(gown) != ng:  # max over the vectors of each gallery tracklet
            S = torch.full((S.shape[0], ng), -2.0, device=dev).scatter_reduce(1, go.expand(S.shape[0], -1), S, reduce="amax")
        qo = torch.from_numpy(qown[i:i + chunk]).to(dev)
        out.scatter_reduce_(0, qo[:, None].expand(-1, ng), S, reduce="amax")  # max over the vectors of each query
    return out.cpu().numpy()


def per_query(S, qcam, qgid, gcam, ggid):
    """Per-query AP, R1, R5 and GT vehicle id (queries with at least one positive in another camera)."""
    ap_, r1, r5, vid = [], [], [], []
    for i in range(S.shape[0]):
        v = np.where(gcam != qcam[i])[0]
        pos = ggid[v] == qgid[i]
        if qgid[i] < 0 or not pos.any():
            continue
        hits = pos[np.argsort(-S[i, v], kind="stable")]
        rk = np.where(hits)[0] + 1
        ap_.append(np.mean(np.arange(1, len(rk) + 1) / rk))
        r1.append(hits[0])
        r5.append(hits[:5].any())
        vid.append(qgid[i])
    return np.array(ap_), np.array(r1, float), np.array(r5, float), np.array(vid)


def evaluate(sp, sel, k, agg, proto, seg=None):
    """seg: Split of the background-removed crops (gallery and queries both from it)."""
    s = seg or sp
    Gv, gown = represent(s, sel, k, agg)
    if proto == "img":
        Qv, qown, qcam, qgid = s.Q, np.arange(len(s.Q)), s.qcam, s.qgid
    else:
        Qv, qown, qcam, qgid = Gv, gown, s.cam, s.gid
    S = scores(Qv, qown, Gv, gown, len(qcam), len(s.keys))
    return per_query(S, qcam, qgid, s.cam, s.gid)


def boot_weights(vid):
    """Cluster bootstrap over vehicles -> weights (boot, queries): each query weighted by the number of draws of its vehicle."""
    uniq, inv = np.unique(vid, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=args.boot).astype(np.float32)
    return counts[:, inv]


def wmean(x, W):
    return (W @ x) / W.sum(1)


def summarise(apq, r1, r5, W, vid):
    m, r = wmean(apq, W), wmean(r1, W)
    return dict(n=int(len(apq)), vehicles=int(len(np.unique(vid))), mAP=float(apq.mean()), R1=float(r1.mean()), R5=float(r5.mean()),
                mAP_ci=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
                R1_ci=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))])


def diff_ci(a, b, W):
    d = wmean(a - b, W)
    return [float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def name(c):
    return f"{c[0]}_k{c[1]}_{c[2]}"


def cost_key(c):
    """Order of preference among configurations of equal accuracy: one stored vector, fewest crops, simplest."""
    return (c[2] == "max", c[1], SIMPLE[c[0]], SIMPLE[c[2]])


rng = np.random.default_rng(0)
res = dict(folder=args.folder, seg_folder=args.seg_folder, query_folder=args.query_folder or args.folder, val=args.val, test=args.test,
           selections=SELECTIONS, aggregations=AGGREGATIONS, ks=KS, default=name(DEFAULT), boot=args.boot, models={})

if args.precision_check:  # effect of the precision of the PyTorch models: default embeddings against embed.py --fp32
    out = dict(folder=args.folder, compared=f"cache/emb/{args.folder} (PyTorch models in fp16) against cache/emb/{args.folder}_fp32 "
                                            "(all models in fp32)", scenarios=[args.val, args.test], models={})
    for model in args.models:
        out["models"][model] = {}
        for scen in (args.val, args.test):
            a, b = Split(args.folder, scen, model), Split(args.folder, scen, model, emb_suffix="_fp32")
            cos = np.concatenate([(x * y).sum(1) for x, y in zip(a.E, b.E)] + [(a.Q * b.Q).sum(1)])
            o = dict(crops=int(len(cos)), cosine_median=float(np.median(cos)), cosine_min=float(cos.min()))
            for proto in ("img", "trk"):
                m = {name(c): [float(evaluate(sp, *c, proto)[0].mean()) for sp in (a, b)] for c in itertools.product(SELECTIONS, KS, AGGREGATIONS)}
                worst = max(m, key=lambda k: abs(m[k][1] - m[k][0]))
                o[proto] = dict(configurations=len(m), max_abs_mAP_diff=abs(m[worst][1] - m[worst][0]), max_at=worst,
                                mean_abs_mAP_diff=float(np.mean([abs(v[1] - v[0]) for v in m.values()])), mAP_default_and_fp32=m)
            out["models"][model][scen] = o
            print(model, scen, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items() if k not in ("img", "trk")},
                  {p: (round(o[p]["max_abs_mAP_diff"], 4), o[p]["max_at"]) for p in ("img", "trk")}, flush=True)
    print("saved", save_json(out, f"precision_check_{args.folder}.json"))
    raise SystemExit

if args.configs_from:  # Part 2: a few configurations on the test scenario
    prev = json.load(open(args.configs_from))
    for model in args.models:
        sp = Split(args.folder, args.test, model, args.query_folder)
        seg = Split(args.seg_folder, args.test, model, args.query_folder + "_seg" if args.query_folder else None) if args.seg_folder else None
        # controls added after Part 1: more crops at the same selection, and the largest-box selection at the same K
        picks = {"default": DEFAULT, "selected": tuple(prev["models"][model]["selected"]["config"]),
                 "single_middle": ("uniform", 1, "mean"), "rule_choice": tuple(prev["rule_choice"]["config"]),
                 "uniform_k10_area": ("uniform", 10, "area"), "largest_k10_area": ("largest", 10, "area")}
        out, keep = {}, {}
        for proto in ("img", "trk"):
            B = None
            for label, c in picks.items():
                for bg in ("original", "background_removed"):
                    if bg == "background_removed" and seg is None:
                        continue
                    apq, r1, r5, vid = evaluate(sp, c[0], c[1], c[2], proto, seg if bg == "background_removed" else None)
                    B = boot_weights(vid) if B is None else B
                    out[f"{proto}/{label}/{bg}"] = dict(config=list(c), **summarise(apq, r1, r5, B, vid))
                    keep[f"{proto}/{label}/{bg}"] = apq
            for label in picks:
                if label != "default":
                    out[f"{proto}/{label}/original"]["mAP_diff_vs_default"] = diff_ci(keep[f"{proto}/{label}/original"], keep[f"{proto}/default/original"], B)
                if seg is not None:
                    out[f"{proto}/{label}/background_removed"]["mAP_diff_vs_original"] = diff_ci(
                        keep[f"{proto}/{label}/background_removed"], keep[f"{proto}/{label}/original"], B)
        res["models"][model] = out
        print(model, {k: round(v["mAP"], 3) for k, v in out.items()}, flush=True)
    print("saved", save_json(res, f"eval_{args.folder}.json"))
    raise SystemExit

configs = list(itertools.product(SELECTIONS, KS, AGGREGATIONS))
store = {}  # per-query AP and bootstrap weights, saved to cache/ for the figures (paired comparisons of any two configurations)
seg_splits = {}


def background(model, scen, proto, c, out):
    """Evaluate configuration c on the background-removed crops (gallery and queries) and compare with the original crops."""
    key = (model, "seg", scen, proto, name(c))
    if key in store:
        return
    if (model, scen) not in seg_splits:
        seg_splits.clear()
        seg_splits[(model, scen)] = (Split(args.folder, scen, model), Split(args.seg_folder, scen, model))
    sp, segsp = seg_splits[(model, scen)]
    Bs = store[(model, "B", scen, proto)]
    apq, r1, r5, vid = evaluate(sp, *c, proto, segsp)
    store[key] = apq
    out["background"].setdefault(scen, {}).setdefault(proto, {})[name(c)] = dict(
        **summarise(apq, r1, r5, Bs, vid), mAP_diff_vs_original=diff_ci(apq, store[(model, "orig", scen, proto, name(c))], Bs))


for model in args.models:
    out = dict(grid={}, selected=None, background={})
    ap = {}
    for scen in (args.val, args.test):
        sp = Split(args.folder, scen, model)
        for proto in ("img", "trk"):
            B = None
            for c in configs:
                apq, r1, r5, vid = evaluate(sp, *c, proto)
                if B is None:
                    B = boot_weights(vid)
                out["grid"].setdefault(scen, {}).setdefault(proto, {})[name(c)] = summarise(apq, r1, r5, B, vid)
                ap[(scen, proto, c)] = apq
                store[(model, "orig", scen, proto, name(c))] = apq
            store[(model, "B", scen, proto)] = B
        print(model, scen, "best img mAP", round(max(v["mAP"] for v in out["grid"][scen]["img"].values()), 4), flush=True)
    # sanity checks: K = 1 makes every aggregation equal; K = 30 makes every selection equal (same candidate set).
    # Compared on mAP: exact score ties between near-duplicate gallery tracklets can flip with float rounding.
    for scen in (args.val, args.test):
        for proto in ("img", "trk"):
            for sel in SELECTIONS:
                a = [ap[(scen, proto, (sel, 1, agg))].mean() for agg in AGGREGATIONS]
                assert max(a) - min(a) < 1e-5, (model, scen, proto, sel, "K=1", a)
            for agg in AGGREGATIONS:
                a = [ap[(scen, proto, (sel, 30, agg))].mean() for sel in SELECTIONS]
                assert max(a) - min(a) < 1e-5, (model, scen, proto, agg, "K=30", a)
    # selection on the validation scenario only (photo-search mAP)
    B = store[(model, "B", args.val, "img")]
    best = max(configs, key=lambda c: ap[(args.val, "img", c)].mean())
    ok = [c for c in configs if diff_ci(ap[(args.val, "img", c)], ap[(args.val, "img", best)], B)[2] >= 0]
    chosen = min(ok, key=cost_key)
    out["selected"] = dict(rule="among configurations not significantly below the best photo-search mAP on the validation scenario: "
                                "one stored vector per tracklet first, then fewest crops, then simplest", best=list(best), config=list(chosen),
                           not_worse_than_best=[name(c) for c in ok])
    for scen in (args.val, args.test):
        for proto in ("img", "trk"):
            for c in {best, chosen}:
                out["grid"][scen][proto][name(c)]["mAP_diff_vs_default"] = diff_ci(ap[(scen, proto, c)], ap[(scen, proto, DEFAULT)],
                                                                                   store[(model, "B", scen, proto)])
    res["models"][model] = out
    print(model, "best", name(best), "selected", name(chosen), flush=True)

# one choice of the selection rule for both public-data models: not significantly below either model's best on the validation
# scenario. This is the output of the rule fixed in advance, not the setting the report recommends in the end.
pub = [m for m in ("siglip2_b", "clipreid") if m in res["models"]]
who = "both public-data models" if len(pub) == 2 else "the evaluated models (" + ", ".join(pub or args.models) + ")"
pub = pub or list(args.models)  # only the reference model was evaluated: apply the rule to it
cand = [c for c in configs if all(name(c) in res["models"][m]["selected"]["not_worse_than_best"] for m in pub)]
if cand:
    choice = min(cand, key=cost_key)
    why = (f"among configurations not significantly below the best {args.val} photo-search mAP for {who}: one stored vector "
           "first, then fewest crops, then simplest")
else:
    choice = max(configs, key=lambda c: np.mean([res["models"][m]["grid"][args.val]["img"][name(c)]["mAP"] for m in pub]))
    why = f"no configuration is within the best for {who}; highest mean {args.val} mAP of these models"
res["rule_choice"] = dict(config=list(choice), rule=why, candidates=[name(c) for c in cand])
for m in args.models:
    o = res["models"][m]
    for scen in (args.val, args.test):
        for proto in ("img", "trk"):
            for c in {DEFAULT, choice, tuple(o["selected"]["config"]), tuple(o["selected"]["best"])}:
                background(m, scen, proto, c, o)
            if choice != DEFAULT:
                o["grid"][scen][proto][name(choice)].setdefault("mAP_diff_vs_default", diff_ci(
                    store[(m, "orig", scen, proto, name(choice))], store[(m, "orig", scen, proto, name(DEFAULT))], store[(m, "B", scen, proto)]))
print("rule choice", name(choice), why)
np.savez_compressed(os.path.join(CACHE, f"eval_ap_{args.folder}.npz"), **{"|".join(k): v for k, v in store.items()})
print("saved", save_json(res, f"eval_{args.folder}.json"))
