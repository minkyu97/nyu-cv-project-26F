"""Architecture C (cluster first, AIC/MTMC style): the tracklet gallery of A is first merged across cameras into
vehicle identities (constrained average-linkage clustering + camera-pair time prior); the query is matched against
identities, and each hit is returned as a whole route (all its sightings in time order).

Example:
  .venv/bin/python arch_c_cluster_search.py --scen S05 --cams c016 c017 c018 c019 --max-frames 600 \\
      --query cache/crops_gt/S05/c019/c019_332_308.jpg --out results/arch_demo
--tau is the clustering similarity threshold (tuned on S02 by exp5c: 0.75 for the default ft_siglip2b_s134, 0.85 ft_clipreid_s134,
0.94 clipreid_pt_c05, 0.76 siglip2_reid).
"""
import argparse

import numpy as np

import arch_lib as L

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
L.add_common_args(ap)
L.add_tracklet_args(ap)
ap.add_argument("--tau", type=float, default=None, help="clustering threshold (default: S02-tuned value of --reid)")
args = ap.parse_args()
TAU = {"ft_siglip2b_s134": 0.75, "ft_clipreid_s134": 0.85, "siglip2_b": 0.93, "clipreid_pt_c05": 0.94, "siglip2_reid": 0.76}  # exp5c, tuned on S02
tau = args.tau if args.tau is not None else TAU.get(args.reid, 0.8)
embedder = L.setup(args)
G, meta, thumbs = L.tracklet_gallery(args, embedder)
prior = L.time_prior_for(args)
clusters = L.cluster_tracklets(G, meta, tau, prior)
in_cluster = {i for c in clusters for i in c}
groups = clusters + [[i] for i in range(len(meta)) if i not in in_cluster]
print(f"{len(meta)} tracklets -> {len(clusters)} multi-camera identities + {len(groups) - len(clusters)} single-camera tracklets (tau {tau})")

C = L.l2n(np.stack([G[g].mean(0) for g in groups]))
cmeta, cthumbs = [], []
for g in groups:
    route = sorted(g, key=lambda i: meta[i]["t0"])
    best = max(g, key=lambda i: meta[i]["best_box"][2] * meta[i]["best_box"][3])
    cmeta.append(dict(cam=meta[route[0]]["cam"], cams=[meta[i]["cam"] for i in route], t0=meta[route[0]]["t0"], t1=meta[route[-1]]["t1"],
                      route=[dict(cam=meta[i]["cam"], t0=meta[i]["t0"], t1=meta[i]["t1"], track=meta[i]["track"]) for i in route]))
    cthumbs.append(thumbs[best])
queries = L.load_queries(args.query)
q = L.l2n(L.embed_bgr(embedder, queries).mean(0))
ranked = L.search(q, C, cmeta, args.topk, rerank=args.rerank)
L.write_outputs(args, "arch_c", queries, ranked, cmeta, cthumbs, dict(identities=len(clusters), tau=tau))
j = ranked[0][0]
print("best identity route:", " -> ".join(f"{r['cam']}@{r['t0']:.0f}s" for r in cmeta[j]["route"]))
