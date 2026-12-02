"""Build the S02 index of one detector x tracker combination with vehicle_search (build_index.build, with GT labels).

One combination per call, so that the GPU is held for one build at a time. Detections are cached per detector (the first
build of a detector computes them); NMS and tracking replay the cached boxes. The wall time of every stage, the per-camera
times and the GPU state (SM clock, temperature, utilisation sampled with nvidia-smi every 2 s) are added to
results/builds.json under the combination's name.

A combination whose index and build record exist is skipped. A stage read from the stage cache in a build never replaces
the recorded time of that stage: its time, per-camera times and GPU state are kept from the earlier record (a stage cached
from the start keeps cameras_computed = 0, which evaluate.py does not report as a build time). Measuring a stage again
requires deleting its cache entry (cache/<stage>/<key>/, keys in the build record).

  uv run python build_indexes.py --detector yolo26x --tracker bytetrack --no-nms --checkpoint <fine-tuned .pt>
  uv run python build_indexes.py --detector rtdetrv2_r50 --tracker botsort --nms        (checkpoint from VS_CHECKPOINT)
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
    """Median SM clock, maximum temperature and median utilisation of the samples in [t0, t1]."""
    s = np.array([x[1:] for x in samples if t0 <= x[0] <= t1]).reshape(-1, 3)
    if not len(s):
        return None
    return dict(samples=int(len(s)), sm_clock_mhz_median=float(np.median(s[:, 0])), temperature_c_max=float(s[:, 1].max()),
                utilization_pct_median=float(np.median(s[:, 2])))


def keep_measured(old, rec):
    """New build record `rec`, with every stage that this build read from the cache (cameras_computed = 0) taken from the
    earlier record `old` if that one measured it: time, per-camera times and the GPU state of detection and embedding."""
    if not old:
        return rec
    for k, v in rec["stages"].items():
        if v["cameras_computed"] == 0 and old["stages"].get(k, {}).get("cameras_computed"):
            rec["stages"][k] = old["stages"][k]
            if k in old["per_camera"]:
                rec["per_camera"][k] = old["per_camera"][k]
            g = {"detections": "detection", "embeddings": "embedding"}.get(k)
            if g:
                rec["gpu"][g] = old["gpu"][g]
    rec["total_seconds"] = round(sum(v["seconds"] for v in rec["stages"].values()), 1)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--detector", choices=common.DETECTORS, required=True)
    ap.add_argument("--tracker", choices=common.TRACKERS, required=True)
    ap.add_argument("--nms", action=argparse.BooleanOptionalAction, required=True, help=f"class-agnostic NMS at IoU {common.NMS_IOU}")
    ap.add_argument("--checkpoint", default=None, help="fine-tuned embedder checkpoint (default: $VS_CHECKPOINT)")
    args = ap.parse_args()
    c = (args.detector, args.nms, args.tracker)
    name, out = common.name(c), common.index_dir(c)
    builds = common.load_json("builds.json") or {}
    if name in builds and os.path.exists(os.path.join(out, "manifest.json")):
        print(f"{name}: index and build record exist; nothing to do")
        return

    from vehicle_search import build_index, embedders

    ckpt = common.checkpoint_path(args.checkpoint)
    cfg = common.build_config(c, ckpt)
    emb_cfg, _ = embedders.resolve(cfg["embedder"])
    if emb_cfg["checkpoint_sha256"] != common.CHECKPOINT_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {emb_cfg['checkpoint_sha256']} differs from the expected {common.CHECKPOINT_SHA256}")

    events = []  # (time, message) of every log line of the build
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
        build_index.build(cfg, [common.SCENARIO], out, with_gt=True)
    finally:
        stop.set()
        th.join()
        build_index.log = orig_log
    t1 = time.time()

    # wall time per stage, from the build's summary line: "wall time per stage (s): detections 95.1 (4 computed), ...; total 312.4"
    summary = next(m for _, m in events if m.startswith("wall time per stage"))
    stages = {k: dict(seconds=float(v), cameras_computed=int(n) if n else None)
              for k, v, n in re.findall(r"(\w+) ([\d.]+)(?: \((\d+) computed\))?", summary.split(":", 1)[1].split(";")[0])}
    total = float(re.search(r"total ([\d.]+)", summary).group(1))
    per_camera = {}  # "<stage> S02 c006: ..., 12.3 s"
    for _, m in events:
        r = re.match(r"(detections|tracks|tracklets|embeddings) (S\d\d) (c\d+): (.*), ([\d.]+) s$", m)
        if r:
            per_camera.setdefault(r.group(1), {})[r.group(3)] = dict(seconds=float(r.group(5)), detail=r.group(4))
    # GPU state while detecting (start of the build to the last detection line) and while embedding (last crops line to
    # the last embedding line); None if the stage was read from the cache
    t_det = max((t for t, m in events if m.startswith("detections ")), default=None)
    t_crops = max((t for t, m in events if m.startswith("crops ")), default=None)
    t_emb = max((t for t, m in events if m.startswith("embeddings ")), default=None)
    gpu = dict(detection=gpu_state(samples, t0, t_det) if stages["detections"]["cameras_computed"] else None,
               embedding=gpu_state(samples, t_crops, t_emb) if stages["embeddings"]["cameras_computed"] and t_crops else None,
               build=gpu_state(samples, t0, t1))
    man = json.load(open(os.path.join(out, "manifest.json")))
    rec = dict(combination=name, detector=c[0], nms=dict(enabled=c[1], iou=common.NMS_IOU if c[1] else None), tracker=c[2],
               index=os.path.relpath(out, common.EXP), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t1)),
               stages=stages, total_seconds=total, per_camera=per_camera, gpu=gpu, counts=man["counts"],
               frames=int(sum(x["frame_range"][1] - x["frame_range"][0] + 1 for x in man["cameras"])),
               cache_keys=man["cache_keys"], code=man["code"], detector_model=man["models"]["detector"],
               embedder_model={k: v for k, v in man["models"]["embedder"].items() if k != "checkpoint"},
               tracker_params=man["config"]["tracker"]["params"])
    builds = common.load_json("builds.json") or {}  # re-read: other builds may have finished meanwhile
    builds[name] = keep_measured(builds.get(name), rec)
    print("saved", common.save_json(dict(sorted(builds.items())), "builds.json"))
    print(f"{name}: {man['counts']['sightings']} sightings; " + ", ".join(f"{k} {v['seconds']:.1f} s" for k, v in stages.items()) + f"; total {total:.1f} s")


if __name__ == "__main__":
    main()
