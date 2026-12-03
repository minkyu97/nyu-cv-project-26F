"""Inputs of the failure analysis that are build outputs and not committed (README, Section 10). CPU only.

  stage caches   the detections, raw tracks and tracklets the final index was built from: copied from a vehicle_search
                 stage cache directory (default: the cache of vehicle_search, `paths.cache` of its configuration) into
                 cache/stages/<stage>/<key>, with the keys of the index manifest; each copy is checked against its
                 config.json. No stage is recomputed.
  queries        the S05 query embeddings of experiments/matching_threshold (its cache/queries/S05.npz, written by its
                 queries.py) copied to cache/queries/S05.npz, if that file exists; otherwise `reference.py embed` creates
                 them with the same code and writes them there.

Order of the scripts: prepare.py, reference.py crops, reference.py embed (GPU), stages.py, decompose.py, attributes.py,
sample.py, case_images.py, summarise_labels.py, crosscheck_page.py, plot_results.py, report_tables.py --check.

  uv run python prepare.py --index <final S05 index> [--stage-cache <vehicle_search cache directory>] [--queries <npz>]
"""
import argparse
import json
import os
import shutil

import common

STAGES = ("detections", "tracks", "tracklets")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="the final S05 index")
    ap.add_argument("--stage-cache", default=None, help="vehicle_search stage cache directory (default: its configured cache)")
    ap.add_argument("--queries", default=os.path.join(common.MT, "cache", "queries", "S05.npz"),
                    help="S05 query embeddings of experiments/matching_threshold")
    args = ap.parse_args()
    from vehicle_search import config
    from vehicle_search.index import load_index

    idx = load_index(args.index)
    common.check_index(idx)
    src_root = args.stage_cache or config.project_path(config.DEFAULTS["paths"]["cache"])
    for stage in STAGES:
        key = idx.manifest["cache_keys"][stage]
        src, dst = os.path.join(src_root, stage, key), os.path.join(common.STAGES, stage, key)
        if os.path.isdir(dst):
            print(f"{stage} {key}: present")
            continue
        if not os.path.isfile(os.path.join(src, "config.json")):
            raise SystemExit(f"stage cache {src} not found; pass the vehicle_search cache directory with --stage-cache")
        cfg = json.load(open(os.path.join(src, "config.json")))
        if cfg["stage"] != stage or cfg["key"] != key:
            raise SystemExit(f"{src} holds {cfg['stage']} {cfg['key']}, not {stage} {key}")
        cams = [c["camera"] for c in idx.manifest["cameras"]]
        missing = [c for c in cams if not os.path.isfile(os.path.join(src, f"{common.SCENARIO}_{c}.npz"))]
        if missing:
            raise SystemExit(f"{src} lacks the cameras {missing}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in ["config.json"] + [f"{common.SCENARIO}_{c}.npz" for c in cams]:
            shutil.copy2(os.path.join(src, f), os.path.join(tmp, f))
        os.replace(tmp, dst)
        print(f"{stage} {key}: copied from {src}")
    if os.path.isfile(common.QUERIES):
        print("queries: present (reference.py embed compares them)")
    elif os.path.isfile(args.queries):
        os.makedirs(os.path.dirname(common.QUERIES), exist_ok=True)
        shutil.copy2(args.queries, common.QUERIES)
        print(f"queries: copied from {args.queries} (reference.py embed compares them)")
    else:
        print("queries: not found; reference.py embed creates them")


if __name__ == "__main__":
    main()
