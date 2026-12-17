"""Build the index of one scenario with the chosen combination (YOLO26x + NMS 0.40 + BoT-SORT, fine-tuned embedder) and GT
labels, and record the wall time of every stage, the GPU state and the index counts in results/builds.json under --name.

  S05  the held-out index. The detections of S05 are read from the stage cache of vehicle_search (cache/ there), which
       holds the YOLO26x detections of all 19 cameras; the build stops before any stage runs if they would have to be
       recomputed (--allow-detection overrides this).
  S02  the selection gallery with the chosen matching method and threshold, rebuilt from the stage caches of
       experiments/detector_tracker_search into cache/indexes/ (every stage is read from the cache).

--selection results/selection.json writes the chosen matching method, its parameters and the threshold into the manifest
(the [matching] section of the build configuration); without it the manifest holds cosine and no threshold. --threshold
replaces the threshold of the selection (the demo index carries 0.74, a decision taken after the S05 evaluation; README,
Section 7.5); method and parameters stay those of the selection.

Index counts recorded with the build: raw tracks, tracklets, sightings, sightings with a GT label, GT tracklets of the
scenario (the GT boxes of one vehicle in one camera) and the GT tracklets covered (some sighting of that camera carries
that vehicle's label). These are properties of the index, not search results.

  uv run python build_indexes.py --scenario S05 --out <index dir> --name S05 --checkpoint <fine-tuned .pt>
  uv run python build_indexes.py --scenario S05 --out <index dir> --name S05_selected --selection results/selection.json
      (the S05 index with the frozen selection: the only one evaluate_s05.py accepts)
  uv run python build_indexes.py --scenario S02 --name S02_selected --selection results/selection.json
  uv run python build_indexes.py --scenario S05 --out <index dir> --name S05_demo --selection results/selection.json --threshold 0.74
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time

import numpy as np

import common


def gpu_sampler(samples, stop, interval=2.0):
    """Append (time, SM clock MHz, temperature C, utilisation %) every `interval` s until `stop` is set."""
    q = "--query-gpu=clocks.sm,temperature.gpu,utilization.gpu"
    while not stop.wait(interval):
        try:
            out = subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            sm, temp, util = (float(x) for x in out.strip().splitlines()[0].split(","))
            samples.append((time.time(), sm, temp, util))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass


def gpu_state(samples, t0, t1):
    s = np.array([x[1:] for x in samples if t0 is not None and t1 is not None and t0 <= x[0] <= t1]).reshape(-1, 3)
    if not len(s):
        return None
    return dict(samples=int(len(s)), sm_clock_mhz_median=float(np.median(s[:, 0])), temperature_c_max=float(s[:, 1].max()),
                utilization_pct_median=float(np.median(s[:, 2])))


def index_counts(out, root, scenario):
    """Counts of the index: from the manifest, and the GT coverage from gt_labels.json and the GT files."""
    from vehicle_search import dataset

    man = json.load(open(os.path.join(out, "manifest.json")))
    sightings = json.load(open(os.path.join(out, "sightings.json")))
    labels = json.load(open(os.path.join(out, "gt_labels.json")))["labels"]
    cams = [c["camera"] for c in man["cameras"]]
    gt_tracklets = {(cm, int(g)) for cm in cams for g in np.unique(dataset.load_gt(root, scenario, cm)[:, 1])}
    covered = {(s["camera"], labels[s["sighting_id"]]) for s in sightings if labels[s["sighting_id"]] >= 0}
    return dict(cameras=man["counts"]["cameras"], tracks=man["counts"]["tracks"], tracklets=man["counts"]["tracklets"],
                tracklets_without_crops=man["counts"]["tracklets_without_crops"], sightings=man["counts"]["sightings"],
                boxes=man["counts"]["boxes"], gt_labelled_sightings=int(sum(v >= 0 for v in labels.values())),
                gt_tracklets=len(gt_tracklets), gt_tracklets_covered=len(covered & gt_tracklets),
                gt_vehicles=len({g for _, g in gt_tracklets}), gt_vehicles_with_a_sighting=len({g for _, g in covered}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--scenario", choices=("S02", "S05"), required=True)
    ap.add_argument("--out", default=None, help="index directory (S02 default: cache/indexes/S02_<combination>_<method>)")
    ap.add_argument("--name", required=True, help="key of the record in results/builds.json")
    ap.add_argument("--checkpoint", default=None, help="fine-tuned embedder checkpoint (default: $VS_CHECKPOINT)")
    ap.add_argument("--selection", default=None, help="results/selection.json: matching method, parameters and threshold for the manifest")
    ap.add_argument("--threshold", type=float, default=None, help="threshold for the manifest instead of the selection's (needs --selection)")
    ap.add_argument("--allow-detection", action="store_true", help="allow the detections to be computed instead of read from the cache")
    args = ap.parse_args()

    from vehicle_search import build_index, config, dataset

    ckpt = common.checkpoint_path(args.checkpoint)
    matching = None
    if args.selection:
        sel = json.load(open(args.selection))
        matching = dict(method=sel["matching"]["method"], params=sel["matching"]["params"], threshold=sel["threshold"]["value"])
        if args.threshold is not None:
            matching["threshold"] = args.threshold
    elif args.threshold is not None:
        raise SystemExit("--threshold needs --selection")
    cache = common.DTS_CACHE if args.scenario == "S02" else None  # S05: the stage cache of vehicle_search
    cfg = common.build_config(ckpt, cache, matching)
    if args.out is None:
        if args.scenario != "S02":
            raise SystemExit("--out is required for S05")
        args.out = os.path.join(common.CACHE, "indexes", f"S02_{common.COMBINATION}_{matching['method'] if matching else 'cosine'}")
    out = os.path.abspath(args.out)
    root, cache_dir = config.project_path(cfg["paths"]["dataset"]), config.project_path(cfg["paths"]["cache"])
    rc, _, _ = build_index.resolve(cfg)
    if rc["embedder"]["checkpoint_sha256"] != common.CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {rc['embedder']['checkpoint_sha256']} differs from the expected {common.CHECKPOINT_SHA256}")
    stages = build_index.stages(cache_dir, rc, None, root)
    cams = dataset.cameras(root, args.scenario)
    cached = {s.name: sum(s.has(args.scenario, c) for c in cams) for s in stages}
    print(f"{args.scenario}: {len(cams)} cameras; cached cameras per stage: {cached}; keys: " + ", ".join(f"{s.name} {s.key}" for s in stages), flush=True)
    if cached["detections"] != len(cams) and not args.allow_detection:
        raise SystemExit(f"the detections of {len(cams) - cached['detections']} cameras are not in the cache under key "
                         f"{stages[0].key} ({os.path.join(cache_dir, 'detections')}); find out why, or pass --allow-detection")

    events = []
    orig_log = build_index.log

    def log(msg):
        events.append((time.time(), msg))
        orig_log(msg)
    build_index.log = log
    samples, stop = [], threading.Event()
    th = threading.Thread(target=gpu_sampler, args=(samples, stop), daemon=True)
    t0 = time.time()
    th.start()
    try:
        build_index.build(cfg, [args.scenario], out, with_gt=True)
    finally:
        stop.set()
        th.join()
        build_index.log = orig_log
    t1 = time.time()

    summary = next(m for _, m in events if m.startswith("wall time per stage"))
    st = {k: dict(seconds=float(v), cameras_computed=int(n) if n else None)
          for k, v, n in re.findall(r"(\w+) ([\d.]+)(?: \((\d+) computed\))?", summary.split(":", 1)[1].split(";")[0])}
    total = float(re.search(r"total ([\d.]+)", summary).group(1))
    per_camera = {}
    for _, m in events:
        r = re.match(r"(detections|tracks|tracklets|embeddings) (S\d\d) (c\d+): (.*), ([\d.]+) s$", m)
        if r:
            per_camera.setdefault(r.group(1), {})[r.group(3)] = dict(seconds=float(r.group(5)), detail=r.group(4))
    t_crops = max((t for t, m in events if m.startswith("crops ")), default=None)
    t_emb = max((t for t, m in events if m.startswith("embeddings ")), default=None)
    man = json.load(open(os.path.join(out, "manifest.json")))
    rec = dict(scenario=args.scenario, index=os.path.basename(out), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t1)),
               stages=st, total_seconds=total, per_camera=per_camera,
               gpu=dict(embedding=gpu_state(samples, t_crops, t_emb) if st["embeddings"]["cameras_computed"] else None,
                        build=gpu_state(samples, t0, t1)),
               counts=index_counts(out, root, args.scenario), frames=int(sum(x["frame_range"][1] - x["frame_range"][0] + 1 for x in man["cameras"])),
               matching=man["matching"], threshold=man["threshold"], cache_keys=man["cache_keys"], code=man["code"],
               detector_model=man["models"]["detector"], nms=man["config"]["nms"], tracker=man["config"]["tracker"]["name"],
               embedder_model={k: v for k, v in man["models"]["embedder"].items() if k != "checkpoint"},
               tracker_params=man["config"]["tracker"]["params"])
    builds = common.load_json("builds.json") or {}
    builds[args.name] = rec
    print("saved", common.save_json(dict(sorted(builds.items())), "builds.json"))
    print(f"{args.name}: {json.dumps(rec['counts'])}; " + ", ".join(f"{k} {v['seconds']:.1f} s" for k, v in st.items()) + f"; total {total:.1f} s")


if __name__ == "__main__":
    main()
