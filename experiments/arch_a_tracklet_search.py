"""Architecture A (recommended): detector -> single-camera tracker -> filtered tracklets -> tracklet Re-ID gallery
-> image query search -> (optional) user-confirmed sighting + camera-pair time prior re-ranking -> timeline.

Example (CityFlowV2 S05, 4 cameras, first 600 frames; the query is a GT crop of a vehicle seen by camera c016):
  .venv/bin/python arch_a_tracklet_search.py --scen S05 --cams c016 c017 c018 c020 c021 --max-frames 400 \\
      --query cache/crops_gt/S05/c019/c019_332_308.jpg --out results/arch_demo
  # after looking at the contact sheet, confirm rank 2 as the right vehicle and re-rank by travel time:
  .venv/bin/python arch_a_tracklet_search.py ... --confirm 2
Arbitrary videos: --videos cam1.mp4 cam2.mp4 --offsets 0 12.5 --fps 10 (no ROI, no time prior).
The gallery is cached in --out, so repeated queries only embed the query image.
"""
import argparse

import arch_lib as L

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
L.add_common_args(ap)
L.add_tracklet_args(ap)
args = ap.parse_args()
embedder = L.setup(args)
G, meta, thumbs = L.tracklet_gallery(args, embedder)
queries = L.load_queries(args.query)
q = L.l2n(L.embed_bgr(embedder, queries).mean(0))
ranked = L.search(q, G, meta, args.topk, L.time_prior_for(args), args.confirm, args.rerank)
L.write_outputs(args, "arch_a", queries, ranked, meta, thumbs, dict(gallery_items=len(meta), confirm=args.confirm))
