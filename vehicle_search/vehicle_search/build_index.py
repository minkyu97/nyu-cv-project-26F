"""Build a search index from a config file: detection -> tracking -> tracklet filter -> candidate crops -> crop
embeddings -> selection and aggregation -> index (index.py).

Every stage except the last is cached per camera under <cache>/<stage>/<key>/, keyed by its resolved configuration and
the key of its input (cache.py), so a build with one stage changed recomputes that stage and the stages after it only.

  uv run python -m vehicle_search.build_index --config configs/default.toml --scenarios S05 --out cache/indexes/s05_yolo26x_botsort
  uv run python -m vehicle_search.build_index --scenarios S02 --cameras c006 --frames 1 300 --out cache/indexes/s02_c006_test
"""
import argparse
import datetime
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from . import cache, config, crops, dataset, detect, gt, index, track, tracklets

DECODE_CHUNK = 1024  # crops decoded and embedded at a time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve(cfg):
    """Resolved configuration of every stage -> (resolved config, detector weights path, embedder checkpoint path)."""
    from . import embedders

    det, det_path = detect.resolve(cfg["detector"])
    emb, ckpt = embedders.resolve(cfg["embedder"])
    nms = dict(enabled=True, iou=cfg["nms"]["iou"]) if cfg["nms"]["enabled"] else dict(enabled=False)
    rc = dict(detector=det, nms=nms, tracker=track.resolve(cfg["tracker"]), filter=dict(cfg["filter"]), crops=dict(cfg["crops"]),
              selection=dict(cfg["selection"]), embedder=emb)
    return rc, det_path, ckpt


def stages(cache_dir, rc, frames, root):
    """The cached stages; each key covers the stage's settings, its code version (VERSION of its module) and its input.
    The input of the detections is the dataset: its root as a resolved real path."""
    from . import embedders

    det = cache.Stage(cache_dir, "detections", dict(detector=rc["detector"], frames=list(frames) if frames else None,
                                                    dataset=os.path.realpath(root), version=detect.VERSION))
    trk = cache.Stage(cache_dir, "tracks", dict(nms=rc["nms"], tracker=rc["tracker"], version=track.VERSION), det.key)
    flt = cache.Stage(cache_dir, "tracklets", dict(filter=rc["filter"], version=tracklets.VERSION), trk.key)
    crp = cache.Stage(cache_dir, "crops", dict(crops=rc["crops"], min_side=crops.MIN_SIDE, jpeg_quality=crops.JPEG_QUALITY,
                                               version=crops.VERSION), flt.key)
    emb = cache.Stage(cache_dir, "embeddings", dict(embedder=rc["embedder"], version=embedders.VERSION), crp.key)
    return det, trk, flt, crp, emb


def code_version():
    """Git commit of the checkout and whether vehicle_search/ has uncommitted changes (None outside git)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=config.PROJECT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--", ".")))
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, git_dirty=None)


def default_out(cache_dir, prefix, scenarios, cameras=None, frames=None):
    """<cache>/indexes/[<prefix>_]<scenarios>[_<cameras>][_f<first>-<last>]: subset builds get names of their own."""
    parts = ([prefix] if prefix else []) + [str(x) for x in scenarios] + [str(c) for c in cameras or []]
    if frames:
        parts.append(f"f{frames[0]}-{frames[1]}")
    return os.path.join(cache_dir, "indexes", "_".join(parts))


def check_inputs(root, out, scenarios, cameras, frames, with_gt):
    """Checks of everything that would otherwise fail only in a later stage -> (jobs [(scenario, camera)], time offsets,
    video info per job)."""
    unknown = [s for s in scenarios if s not in dataset.SPLIT_OF]
    if unknown or len(set(scenarios)) != len(scenarios) or not scenarios:
        raise ValueError(f"scenarios must be distinct names from {', '.join(dataset.SPLIT_OF)}, got {', '.join(map(str, scenarios)) or 'none'}")
    detect.check_frames(frames)
    index.check_output(out)
    jobs = [(s, c) for s in scenarios for c in dataset.cameras(root, s) if not cameras or c in cameras]
    missing = sorted(set(cameras or []) - {c for _, c in jobs})
    if missing:
        raise ValueError(f"no camera {', '.join(missing)} in {', '.join(scenarios)}")
    offsets = {s: dataset.time_offsets(root, s) for s in scenarios}
    no_offset = [f"{s} {c}" for s, c in jobs if c not in offsets[s]]
    if no_offset:
        raise ValueError(f"no time offset in cam_timestamp for {', '.join(no_offset)}")
    if with_gt:
        no_gt = [f"{s} {c}" for s, c in jobs if not os.path.isfile(os.path.join(dataset.cam_dir(root, s, c), "gt", "gt.txt"))]
        if no_gt:
            raise ValueError(f"GT labels requested, but there is no gt/gt.txt for {', '.join(no_gt)}")
    for s, c in jobs:
        dataset.load_roi(root, s, c)  # raises if roi.jpg is missing or unreadable
    info = {j: dataset.video_info(root, *j) for j in jobs}
    if frames:
        late = [f"{s} {c} ({n} frames)" for (s, c), v in info.items()
                if frames[0] > (n := dataset.expected_frames(root, s, c, v["frame_count"]))]
        if late:
            raise ValueError(f"frame range {frames[0]}-{frames[1]} starts after the last frame of {', '.join(late)}")
    return jobs, offsets, info


def manifest_matching(cfg):
    """The manifest's matching method and parameters and its "Not found" threshold, from the [matching] section."""
    m = cfg["matching"]
    return dict(matching=dict(method=m["method"], params=dict(m["params"])),
                threshold=None if m["threshold"] is None else float(m["threshold"]))


def build(cfg, scenarios, out=None, cameras=None, frames=None, with_gt=False):
    """Build the index of `scenarios` (optionally only `cameras` and the frame range `frames` = (first, last)) into `out`."""
    t_build = time.time()
    root, cache_dir = config.project_path(cfg["paths"]["dataset"]), config.project_path(cfg["paths"]["cache"])
    out = os.path.abspath(out or default_out(cache_dir, None, scenarios, cameras, frames))
    jobs, offsets, info = check_inputs(root, out, scenarios, cameras, frames, with_gt)
    rc, det_path, ckpt = resolve(cfg)
    if rc["crops"]["max_side"] < rc["embedder"]["input_size"]:
        log(f"warning: crops.max_side {rc['crops']['max_side']} is below the embedder input size {rc['embedder']['input_size']}")
    det_s, trk_s, flt_s, crp_s, emb_s = stages(cache_dir, rc, frames, root)
    log(f"{len(jobs)} cameras of {', '.join(scenarios)}; cache keys: " + ", ".join(f"{s.name} {s.key}" for s in (det_s, trk_s, flt_s, crp_s, emb_s)))
    timing, computed = {}, {}

    def run_stage(stage, fn):
        t, n = time.time(), 0
        for scen, cam in jobs:
            if stage.has(scen, cam):
                log(f"{stage.name} {scen} {cam}: cached")
                continue
            t1 = time.time()
            msg = fn(scen, cam)
            n += 1
            log(f"{stage.name} {scen} {cam}: {msg}, {time.time() - t1:.1f} s")
        timing[stage.name], computed[stage.name] = time.time() - t, n

    # 1. detections (GPU)
    model = {}

    def do_detect(scen, cam):
        if "run" not in model:
            model["run"] = detect.load(rc["detector"], det_path)
        expected = dataset.expected_frames(root, scen, cam, info[(scen, cam)]["frame_count"])
        rows, rng = detect.detect_camera(model["run"], dataset.video_path(root, scen, cam), expected, frames, rc["detector"]["batch"])
        det_s.save(scen, cam, rows=rows, frame_range=np.array(rng))
        return f"{len(rows)} boxes in frames {rng[0]}-{rng[1]}"
    run_stage(det_s, do_detect)
    model.clear()

    # 2. tracks, 3. tracklets (CPU)
    def do_track(scen, cam):
        d = det_s.load(scen, cam)
        rows = track.track_camera(d["rows"], d["frame_range"], rc["tracker"], rc["nms"])
        trk_s.save(scen, cam, rows=rows)
        return f"{len(np.unique(rows[:, 1]))} tracks"
    run_stage(trk_s, do_track)

    def do_filter(scen, cam):
        rows = trk_s.load(scen, cam)["rows"]
        keep = tracklets.filter_tracklets(rows, dataset.load_roi(root, scen, cam), **rc["filter"])
        flt_s.save(scen, cam, rows=np.concatenate(list(keep.values())) if keep else np.zeros((0, 8)),
                   tracks=np.array(len(np.unique(rows[:, 1]))))
        return f"{len(keep)} tracklets"
    run_stage(flt_s, do_filter)

    # 4. candidate crops and thumbnails (CPU, one process per camera)
    t = time.time()
    todo = [j for j in jobs if not crp_s.has(*j)]
    for j in jobs:
        if j not in todo:
            log(f"crops {j[0]} {j[1]}: cached")
    if todo:
        crp_s.prepare()
        c = rc["crops"]
        args = [(dataset.video_path(root, *j), flt_s.path(*j), crp_s.path(*j), c["candidates"], c["margin"], c["max_side"]) for j in todo]
        with ProcessPoolExecutor(min(cfg["run"]["workers"], len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            for j, (ntr, nrec) in zip(todo, ex.map(crops.run_job, args)):
                log(f"crops {j[0]} {j[1]}: {nrec} crops of {ntr} tracklets")
    timing["crops"], computed["crops"] = time.time() - t, len(todo)

    # 5. embeddings of all candidate crops (GPU)
    def do_embed(scen, cam):
        from . import embedders

        if "emb" not in model:
            model["emb"] = embedders.build(rc["embedder"], ckpt)
        c = crp_s.load(scen, cam)
        cand = np.where(c["kind"] == crops.CANDIDATE)[0]
        E = [np.zeros((0, model["emb"].dim), np.float32)]
        with ThreadPoolExecutor(8) as ex:
            for i in range(0, len(cand), DECODE_CHUNK):
                E.append(model["emb"].embed(list(ex.map(lambda k: crops.decode_rgb(c, k), cand[i:i + DECODE_CHUNK]))))
        emb_s.save(scen, cam, emb=np.concatenate(E))
        return f"{len(cand)} crops"
    run_stage(emb_s, do_embed)
    model.clear()

    # 6. selection and aggregation -> index
    t = time.time()
    sel = rc["selection"]
    sightings, E, box_rows, box_off, thumbs, labels, cams_info, dropped = [], [], [], [0], {}, {}, [], 0
    for scen, cam in jobs:
        f = flt_s.load(scen, cam)
        rows, c, emb = f["rows"], crp_s.load(scen, cam), emb_s.load(scen, cam)["emb"]
        trs = {int(tid): rows[rows[:, 1] == tid] for tid in np.unique(rows[:, 1])}
        cand = np.where(c["kind"] == crops.CANDIDATE)[0]
        thumb = {int(c["tid"][i]): i for i in np.where(c["kind"] == crops.THUMBNAIL)[0]}
        fps, off = info[(scen, cam)]["fps"], offsets[scen][cam]
        lab = gt.gt_labels(trs, dataset.load_gt(root, scen, cam)) if with_gt else {}
        n0 = len(sightings)
        for tid, r in trs.items():
            idx = np.where(c["tid"][cand] == tid)[0]  # rows of emb
            if not len(idx):
                dropped += 1
                continue
            area = c["box"][cand[idx], 2] * c["box"][cand[idx], 3]
            s = crops.select(area, sel["method"], sel["k"])
            sid = index.sighting_id(scen, cam, tid)
            E.append(crops.aggregate(emb[idx[s]], area[s], sel["aggregation"]))
            sightings.append(dict(sighting_id=sid, scenario=scen, camera=cam, track_id=tid, first_frame=int(r[0, 0]), last_frame=int(r[-1, 0]),
                                  num_detections=len(r), start_time=round(dataset.sync_time(r[0, 0], fps, off), 3),
                                  end_time=round(dataset.sync_time(r[-1, 0], fps, off), 3),
                                  embedding_frames=sorted(int(x) for x in c["frame"][cand[idx[s]]]), thumbnail=f"thumbs/{sid}.jpg"))
            box_rows.append(r[:, [0, 2, 3, 4, 5, 6]])
            box_off.append(box_off[-1] + len(r))
            thumbs[sid] = crops.jpeg_bytes(c, thumb.get(tid, cand[idx[np.argmax(area)]]))
            if with_gt:
                labels[sid] = lab[tid]
        rng = det_s.load(scen, cam)["frame_range"]
        cams_info.append(dict(scenario=scen, camera=cam, frame_count=info[(scen, cam)]["frame_count"], frame_range=[int(rng[0]), int(rng[1])],
                              fps=fps, time_offset=off, width=info[(scen, cam)]["width"], height=info[(scen, cam)]["height"],
                              tracks=int(f["tracks"]), tracklets=len(trs), sightings=len(sightings) - n0))
    if not sightings:
        raise ValueError("no sightings: nothing to index")
    from . import embedders

    manifest = dict(
        format_version=index.FORMAT_VERSION, name=os.path.basename(os.path.abspath(out)),
        created_utc=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), scenarios=list(scenarios), cameras=cams_info,
        counts=dict(cameras=len(jobs), tracks=sum(x["tracks"] for x in cams_info), tracklets=sum(x["tracklets"] for x in cams_info),
                    tracklets_without_crops=dropped, sightings=len(sightings), boxes=int(box_off[-1])),
        config=rc, models=dict(detector=detect.provenance(rc["detector"]), embedder=embedders.provenance(rc["embedder"])),
        embedding_dim=int(len(E[0])), **manifest_matching(cfg), code=code_version(),
        cache_keys={s.name: s.key for s in (det_s, trk_s, flt_s, crp_s, emb_s)})
    gt_out = dict(rule=gt.RULE, iou_thr=gt.IOU_THR, labels=labels) if with_gt else None
    out = index.write_index(out, manifest, sightings, np.array(E, np.float32), np.concatenate(box_rows), np.array(box_off), thumbs, gt_out)
    timing["index"] = time.time() - t
    log(f"index {out}: {len(sightings)} sightings from {len(jobs)} cameras ({dropped} tracklets without crops)")
    log("wall time per stage (s): " + ", ".join(f"{k} {v:.1f}" + (f" ({computed[k]} computed)" if k in computed else "") for k, v in timing.items())
        + f"; total {time.time() - t_build:.1f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", default=os.path.join(config.PROJECT, "configs", "default.toml"))
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="index directory (default: <cache>/indexes/<config name>_<scenarios>[_<cameras>][_f<first>-<last>])")
    ap.add_argument("--cameras", nargs="+", default=None, help="only these cameras")
    ap.add_argument("--frames", nargs=2, type=int, default=None, metavar=("FIRST", "LAST"), help="only this frame range (1-based)")
    ap.add_argument("--gt-labels", action="store_true", help="write gt_labels.json (evaluation only)")
    args = ap.parse_args()
    cfg = config.load_config(args.config)
    frames = tuple(args.frames) if args.frames else None
    out = args.out or default_out(config.project_path(cfg["paths"]["cache"]), os.path.splitext(os.path.basename(args.config))[0],
                                  args.scenarios, args.cameras, frames)
    build(cfg, args.scenarios, out, args.cameras, frames, args.gt_labels)


if __name__ == "__main__":
    main()
