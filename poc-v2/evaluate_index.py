"""Evaluate an index built by build_index.py with its ground truth, through the same code path as the demo.

Every GT vehicle that our sightings link to >= 2 indexed cameras becomes one query (its largest GT box, cropped from the
video); its own camera is excluded. Requires GT (gt/gt.txt) for the indexed scenario.

  cd poc-v2
  .venv/bin/python evaluate_index.py --index index/S05_1000
"""
import argparse
import time

import numpy as np

import core

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--index", required=True)
ap.add_argument("--topk", type=int, default=10)
ap.add_argument("--threshold", type=float, default=core.NOT_FOUND_THRESHOLD)
ap.add_argument("--tau", type=float, default=None,
                help="route clustering threshold; another value than the index's re-clusters the stored embeddings at start")
ap.add_argument("--time-prior", choices=["ordered", "either"], default="ordered",
                help="camera-pair travel-time prior: 'ordered' = direction seen in training (as indexed), 'either' = either "
                     "direction (re-clusters at start; also used by the re-ranking of tab 3)")
a = ap.parse_args()

eng = core.Engine(a.index, 0.3, tau=a.tau, time_prior=a.time_prior)
Q = eng.dataset_queries(limit=10 ** 9)
if not Q:
    raise SystemExit("this index has no ground truth (gt_id) -> nothing to evaluate")
K, thr = a.topk, a.threshold
r1, crec, vr1, vcrec, nf, lat, prec, pos, neg = [], [], [], [], [], [], [], [], []
for q in Q:
    img = eng.query_crop(q)
    t = time.time()
    e = eng.embed(img)
    S, V = eng.sightings(e, q["cam"])[:K], eng.vehicles(e, q["cam"])[:K]
    lat.append(time.time() - t)
    ok = lambda j: eng.meta[j]["gt_id"] == q["gt_id"]  # noqa: E731
    truth = set(q["cams"])
    r1.append(ok(S[0][0]))
    nf.append(S[0][1] < thr)
    crec.append(len({eng.meta[j]["cam"] for j, _ in S if ok(j)} & truth) / len(truth))
    above = [j for j, s in S if s >= thr]
    prec.append(np.mean([ok(j) for j in above]) if above else np.nan)
    vr1.append(sum(ok(i) for i in V[0][0]) * 2 > len(V[0][0]))
    vcrec.append(len({eng.meta[i]["cam"] for mem, _ in V for i in mem if ok(i)} & truth) / len(truth))
    for j, s in S:
        (pos if ok(j) else neg).append(s)
p = lambda v: f"p10 {np.percentile(v, 10):.2f} / median {np.median(v):.2f} / p90 {np.percentile(v, 90):.2f}"  # noqa: E731
print(f"queries: {len(Q)} GT vehicles in >= 2 indexed cameras (query camera excluded), top-{K}, threshold {thr}")
print(f"sightings: R1 {np.mean(r1):.3f}, camera recall@{K} {np.mean(crec):.3f}, precision above threshold {np.nanmean(prec):.3f}")
print(f"vehicles : R1 {np.mean(vr1):.3f}, camera recall@{K} {np.mean(vcrec):.3f}")
print(f"'not found' although the vehicle is indexed: {np.mean(nf):.1%}")
print(f"scores in top-{K}: same vehicle {p(pos)}; other vehicles {p(neg)}")
print(f"query latency (embedding + both rankings): mean {np.mean(lat[1:] or lat) * 1e3:.0f} ms")
