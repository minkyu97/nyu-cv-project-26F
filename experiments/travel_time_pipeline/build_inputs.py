"""Build the sighting sets of main's final pipeline and export them in the cache format of experiments/travel_time.

  index      predicted sets (S05_pipe, S05_pipe_f1000): vehicle_search.build_index.build() with main's final
             configuration (common.build_config) and GT labels; detections are computed by vehicle_search itself
  gt-crops   GT sets (S04_gt, S05_gt, S05_gt_f1000): the candidate crops of every GT tracklet (all GT boxes of one
             vehicle in one camera; frames <= 1000 for the small set), cut by vehicle_search's crop code with the index
             settings (30 evenly spaced candidates, 5 % margin, longest side 512 px, JPEG quality 92)
  gt-embed   embeddings of those candidate crops with a vehicle_search embedder
  export     cache/tt/<set>/index.json + <model>.npy + <model>.json in the format read by travel_time/evaluate.py:
             each tracklet lists only its K = 10 selected crops (the 10 largest candidates, as in the index), so that
             evaluate.load_set's area-weighted mean is the sighting embedding of the pipeline. For the predicted sets
             the result is checked against the index's embeddings.npy.

  uv run python build_inputs.py index --set S05_pipe --embedder siglip2_b_256
  uv run python build_inputs.py gt-crops --set S05_gt
  uv run python build_inputs.py gt-embed --set S05_gt --embedder siglip2_b_256
  uv run python build_inputs.py export --set S05_gt --embedder siglip2_b_256
  (--embedder finetuned needs --checkpoint or VS_CHECKPOINT. Its whole-file SHA-256 must be common.CHECKPOINT_SHA256,
   #11's checkpoint, unless another value is named with --checkpoint-sha256; that value must be listed in
   common.FINETUNED_CHECKPOINTS and gives the run label, e.g. ft_6966558f -> indexes/<set>_ft_6966558f,
   gt/<set>/emb_ft_6966558f, exported model vs_ft_6966558f. The actual SHA-256 goes into every build record.)
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import common


def git_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=common.EXP, capture_output=True, text=True).stdout.strip()
    return dict(commit=run("git", "rev-parse", "HEAD"),
                dirty_paths=run("git", "status", "--porcelain", "--", "../../vehicle_search", ".", "../travel_time").splitlines())


def gpu_info():
    import torch

    if not torch.cuda.is_available():
        return None
    return dict(name=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                torch=torch.__version__, torch_cuda=torch.version.cuda)


def record(kind, name, rec):
    """Append a build record to results/builds.json under kind/name (a list, newest last)."""
    path = os.path.join(common.OUT, "builds.json")
    d = common.load_json(path) or {}
    d.setdefault(kind, {}).setdefault(name, []).append(rec)
    common.save_json(d, path)


def resolve_embedder(name, checkpoint, expected_sha256=None):
    """-> (config, resolved embedder settings, checkpoint path, run label). For finetuned the file's SHA-256 must equal
    expected_sha256 (default: #11's common.CHECKPOINT_SHA256)."""
    from vehicle_search import embedders

    ck = common.checkpoint_path(checkpoint) if name == "finetuned" else None
    cfg = common.build_config(name, ck)
    rc, path = embedders.resolve(cfg["embedder"])
    if name != "finetuned":
        if expected_sha256:
            raise SystemExit("--checkpoint-sha256 applies only to --embedder finetuned")
        return cfg, rc, path, common.run_label(name)
    want = expected_sha256 or common.CHECKPOINT_SHA256
    if rc["checkpoint_sha256"] != want:
        raise SystemExit(f"checkpoint SHA-256 {rc['checkpoint_sha256']} differs from the expected {want}"
                         + ("" if expected_sha256 else " (#11's; name another listed checkpoint with --checkpoint-sha256)"))
    label = common.run_label(name, want)
    print(f"finetuned checkpoint {path}: SHA-256 {want} -> run label {label}", flush=True)
    return cfg, rc, path, label


def checkpoint_record(rc, label):
    if rc["name"] != "finetuned":
        return None
    info = common.FINETUNED_CHECKPOINTS[rc["checkpoint_sha256"]]
    return dict(label=label, sha256=rc["checkpoint_sha256"], file=rc["checkpoint"], default=rc["checkpoint_sha256"] == common.CHECKPOINT_SHA256,
                source=info["source"], epoch=rc.get("epoch"), val_mAP=rc.get("val_mAP"))


def label_of(args):
    """Run label of an export from the embedder and --checkpoint-sha256, without loading the checkpoint."""
    if args.embedder != "finetuned":
        return common.run_label(args.embedder)
    return common.run_label("finetuned", args.checkpoint_sha256 or common.CHECKPOINT_SHA256)


# ── predicted sets ──────────────────────────────────────────────────────────
def cmd_index(args):
    from vehicle_search import build_index

    spec = common.PIPE_SETS[args.set]
    cfg, rc, _, label = resolve_embedder(args.embedder, args.checkpoint, args.checkpoint_sha256)
    out = common.index_dir(args.set, label)
    if os.path.exists(os.path.join(out, "manifest.json")) and not args.rebuild:
        print(f"{out} exists; pass --rebuild to build it again")
        return
    t0 = time.time()
    build_index.build(cfg, [spec["scen"]], out, cameras=spec["cams"], frames=spec["frames"], with_gt=True)
    man = json.load(open(os.path.join(out, "manifest.json")))
    record("index", f"{args.set}_{label}", dict(checkpoint=checkpoint_record(rc, label),
        finished_utc=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), wall_s=round(time.time() - t0, 1),
        host=platform.node(), gpu=gpu_info(), git=git_state(), counts=man["counts"], cache_keys=man["cache_keys"],
        models=man["models"], code=man["code"]))


# ── GT sets ─────────────────────────────────────────────────────────────────
def gt_tracklets(root, scen, cam, max_frame):
    """{GT id: rows [frame, id, x, y, w, h] sorted by frame} (frames <= max_frame if given)."""
    from vehicle_search import dataset

    gt = dataset.load_gt(root, scen, cam)
    if max_frame:
        gt = gt[gt[:, 0] <= max_frame]
    out = {}
    for g in np.unique(gt[:, 1]):
        r = gt[gt[:, 1] == g]
        out[int(g)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def gt_crop_job(job):
    from vehicle_search import cache, crops, dataset

    root, scen, cam, max_frame, dst = job
    trs = gt_tracklets(root, scen, cam, max_frame)
    out = crops.extract_camera(dataset.video_path(root, scen, cam), trs, common.CANDIDATES, common.MARGIN, common.MAX_SIDE)
    cache.write_npz(dst, **out)
    return len(trs), int((out["kind"] == crops.CANDIDATE).sum())


def gt_dirs(name):
    return os.path.join(common.GT_CACHE, name, "crops")


def cmd_gt_crops(args):
    from vehicle_search import config, dataset

    spec = common.GT_SETS[args.set]
    cfg = common.build_config("siglip2_b_256")
    root = config.project_path(cfg["paths"]["dataset"])
    cams = spec["cams"] or dataset.cameras(root, spec["scen"])
    d = gt_dirs(args.set)
    os.makedirs(d, exist_ok=True)
    todo = [c for c in cams if not os.path.exists(os.path.join(d, f"{c}.npz"))]
    t0 = time.time()
    with ProcessPoolExecutor(min(args.workers, max(1, len(todo))), mp_context=multiprocessing.get_context("spawn")) as ex:
        jobs = [(root, spec["scen"], c, spec["max_frame"], os.path.join(d, f"{c}.npz")) for c in todo]
        for c, (ntr, ncand) in zip(todo, ex.map(gt_crop_job, jobs)):
            print(f"gt-crops {args.set} {c}: {ntr} GT tracklets, {ncand} candidate crops", flush=True)
    common.save_json(dict(set=args.set, **spec, cameras=cams, candidates=common.CANDIDATES, margin=common.MARGIN,
                          max_side=common.MAX_SIDE, crop_code="vehicle_search.crops.extract_camera"),
                     os.path.join(d, "config.json"))
    if todo:
        record("gt_crops", args.set, dict(wall_s=round(time.time() - t0, 1), cameras_computed=len(todo), host=platform.node(),
                                          git=git_state()))


def cmd_gt_embed(args):
    from vehicle_search import crops, embedders

    spec = common.GT_SETS[args.set]
    _, rc, path, label = resolve_embedder(args.embedder, args.checkpoint, args.checkpoint_sha256)
    src = gt_dirs(args.set)
    cams = json.load(open(os.path.join(src, "config.json")))["cameras"]
    dst = os.path.join(common.GT_CACHE, args.set, f"emb_{label}")
    os.makedirs(dst, exist_ok=True)
    todo = [c for c in cams if not os.path.exists(os.path.join(dst, f"{c}.npy"))]
    if not todo:
        print(f"{dst}: all cameras embedded")
        return
    model, t0, n, t_emb = embedders.build(rc, path), time.time(), 0, 0.0
    for cam in todo:
        with np.load(os.path.join(src, f"{cam}.npz")) as z:
            c = {k: z[k] for k in z.files}
        cand = np.where(c["kind"] == crops.CANDIDATE)[0]
        E = [np.zeros((0, model.dim), np.float32)]
        with ThreadPoolExecutor(8) as ex:
            for i in range(0, len(cand), 1024):
                ims = list(ex.map(lambda k: crops.decode_rgb(c, k), cand[i:i + 1024]))
                t1 = time.time()
                E.append(model.embed(ims))
                t_emb += time.time() - t1
        np.save(os.path.join(dst, f"{cam}.npy.tmp.npy"), np.concatenate(E))
        os.replace(os.path.join(dst, f"{cam}.npy.tmp.npy"), os.path.join(dst, f"{cam}.npy"))
        n += len(cand)
        print(f"gt-embed {args.set} {args.embedder} {cam}: {len(cand)} crops", flush=True)
    meta = {k: v for k, v in rc.items() if k != "checkpoint"}
    common.save_json(dict(embedder=meta, provenance=embedders.provenance(rc), label=label), os.path.join(dst, "config.json"))
    record("gt_embed", f"{args.set}_{label}", dict(checkpoint=checkpoint_record(rc, label),
        wall_s=round(time.time() - t0, 1), embed_s=round(t_emb, 1), crops=n, crops_per_s=round(n / max(t_emb, 1e-9), 1),
        host=platform.node(), gpu=gpu_info(), git=git_state(), embedder=meta))


# ── export to the travel_time cache format ──────────────────────────────────
def row_keys(index):  # = experiments/travel_time/tracklets.py::row_keys
    return [[t["cam"], t["tid"], c["frame"], c["box"]] for t in index["tracklets"] for c in t["crops"]]


def order_hash(keys):  # = experiments/travel_time/tracklets.py::order_hash
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def l2n(x):  # = experiments/travel_time/evaluate.py::l2n
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def select_crops(c, emb, tid):
    """The K selected candidates of one tracklet: (frames, boxes, embeddings), as in build_index stage 6."""
    from vehicle_search import crops

    cand = np.where(c["kind"] == crops.CANDIDATE)[0]
    idx = np.where(c["tid"][cand] == tid)[0]
    if not len(idx):
        return None
    area = c["box"][cand[idx], 2] * c["box"][cand[idx], 3]
    s = crops.select(area, common.SELECTION, common.K)
    return c["frame"][cand[idx[s]]], c["box"][cand[idx[s]]], emb[idx[s]]


def tracklet_record(cam, tid, gid, first, last, n, fps, off, sel):
    frames, boxes, e = sel
    return dict(cam=cam, tid=int(tid), gid=int(gid), first=int(first), last=int(last), n=int(n),
                t0=float(off + (first - 1) / fps), t1=float(off + (last - 1) / fps),
                crops=[dict(frame=int(f), box=[float(v) for v in b], file=None) for f, b in zip(frames, boxes)]), e


def export_pipe(name, label):
    from vehicle_search import index as vindex

    idx = vindex.load_index(common.index_dir(name, label))
    man = idx.manifest
    labels = json.load(open(os.path.join(common.index_dir(name, label), "gt_labels.json")))["labels"]
    keys = man["cache_keys"]
    stage = lambda s, scen, cam: os.path.join(common.VS_CACHE, s, keys[s], f"{scen}_{cam}.npz")
    cams = {(c["scenario"], c["camera"]): c for c in man["cameras"]}
    tracklets, E, dev, loaded = [], [], 0.0, {}
    for i, s in enumerate(idx.sightings):
        k = (s["scenario"], s["camera"])
        if k not in loaded:
            with np.load(stage("crops", *k)) as z:
                c = {q: z[q] for q in z.files}
            with np.load(stage("embeddings", *k)) as z:
                loaded = {k: (c, z["emb"])}
        c, emb = loaded[k]
        sel = select_crops(c, emb, s["track_id"])
        if sorted(int(f) for f in sel[0]) != s["embedding_frames"]:
            raise SystemExit(f"{s['sighting_id']}: selected frames differ from the index")
        ci = cams[k]
        rec, e = tracklet_record(s["camera"], s["track_id"], labels[s["sighting_id"]], s["first_frame"], s["last_frame"],
                                 s["num_detections"], ci["fps"], ci["time_offset"], sel)
        area = np.array([b[2] * b[3] for b in (cr["box"] for cr in rec["crops"])])
        w = l2n((e * (area / area.sum())[:, None]).sum(0))  # as evaluate.load_set
        dev = max(dev, float(np.abs(w - idx.embeddings[i]).max()))
        tracklets.append(rec)
        E.append(e)
    from vehicle_search import config, dataset

    root = config.project_path(common.build_config("siglip2_b_256")["paths"]["dataset"])
    gt_cov = {}
    for (scen, cam), ci in cams.items():
        gt = dataset.load_gt(root, scen, cam)
        gt = gt[(gt[:, 0] >= ci["frame_range"][0]) & (gt[:, 0] <= ci["frame_range"][1])]
        covered = {t["gid"] for t in tracklets if t["cam"] == cam and t["gid"] >= 0}
        gt_cov[cam] = (len(np.unique(gt[:, 1])), len(covered))
    stats = dict(tracks=man["counts"]["tracks"], kept=man["counts"]["tracklets"], sightings=man["counts"]["sightings"],
                 tracklets_without_crops=man["counts"]["tracklets_without_crops"],
                 labelled_gt=sum(t["gid"] >= 0 for t in tracklets), unlabelled=sum(t["gid"] < 0 for t in tracklets),
                 gt_tracklets=sum(v[0] for v in gt_cov.values()), gt_tracklets_covered=sum(v[1] for v in gt_cov.values()))
    spec = common.PIPE_SETS[name]
    source = dict(kind="pipeline", index=os.path.relpath(common.index_dir(name, label), common.EXP),
                  index_manifest=dict(models=man["models"], cache_keys=keys, code=man["code"], created_utc=man["created_utc"],
                                      config={k: man["config"][k] for k in ("detector", "nms", "tracker", "filter", "crops", "selection")}),
                  label_rule=json.load(open(os.path.join(common.index_dir(name, label), "gt_labels.json")))["rule"],
                  max_abs_dev_from_index_embeddings=dev)
    if dev > 1e-5:
        raise SystemExit(f"{name}: exported sighting embeddings deviate from the index by {dev}")
    return tracklets, E, dict(scen=spec["scen"], source="pipeline", cams=spec["cams"],
                              max_frame=spec["frames"][1] if spec["frames"] else None), stats, source, man["config"]["embedder"]


def export_gt(name, label):
    from vehicle_search import config, dataset

    spec = common.GT_SETS[name]
    cfg = common.build_config("siglip2_b_256")
    root = config.project_path(cfg["paths"]["dataset"])
    src, edir = gt_dirs(name), os.path.join(common.GT_CACHE, name, f"emb_{label}")
    cams = json.load(open(os.path.join(src, "config.json")))["cameras"]
    info = {c: dataset.video_info(root, spec["scen"], c) for c in cams}
    offs = dataset.time_offsets(root, spec["scen"])
    tracklets, E, dropped = [], [], 0
    for cam in cams:
        with np.load(os.path.join(src, f"{cam}.npz")) as z:
            c = {q: z[q] for q in z.files}
        emb = np.load(os.path.join(edir, f"{cam}.npy"))
        for gid, r in gt_tracklets(root, spec["scen"], cam, spec["max_frame"]).items():
            sel = select_crops(c, emb, gid)
            if sel is None:
                dropped += 1
                continue
            rec, e = tracklet_record(cam, gid, gid, r[0, 0], r[-1, 0], len(r), info[cam]["fps"], offs[cam], sel)
            tracklets.append(rec)
            E.append(e)
    source = dict(kind="gt", crops=os.path.relpath(src, common.EXP), embeddings=os.path.relpath(edir, common.EXP),
                  dropped_no_crop=dropped)
    emb_cfg = json.load(open(os.path.join(edir, "config.json")))["embedder"]
    return tracklets, E, dict(scen=spec["scen"], source="gt", cams=spec["cams"], max_frame=spec["max_frame"]), None, source, emb_cfg


def cmd_export(args):
    label = label_of(args)
    name, model = args.set, common.tt_model(label)
    if name in common.PIPE_SETS:
        tracklets, E, spec, stats, source, emb_cfg = export_pipe(name, label)
    else:
        tracklets, E, spec, stats, source, emb_cfg = export_gt(name, label)
    if args.embedder == "finetuned":
        used = emb_cfg.get("checkpoint_sha256") or source.get("index_manifest", {}).get("models", {}).get("embedder", {}).get("checkpoint_sha256")
        if used != (args.checkpoint_sha256 or common.CHECKPOINT_SHA256):
            raise SystemExit(f"{name}: the embeddings were made with checkpoint {used}, not the named one")
    out = os.path.join(common.TT_CACHE, name)
    os.makedirs(out, exist_ok=True)
    index = dict(set=name, **spec, k_crops=common.K, tracklets=tracklets, crops_saved=False,
                 dropped_no_crop=source.get("dropped_no_crop", 0), predicted_filter=stats,
                 selection=f"{common.K} largest of up to {common.CANDIDATES} evenly spaced candidates, area-weighted mean",
                 crop_settings=dict(candidates=common.CANDIDATES, margin=common.MARGIN, max_side=common.MAX_SIDE, jpeg_quality=92),
                 source_info=source)
    keys = row_keys(index)
    index["row_order_sha256"] = order_hash(keys)
    ipath = os.path.join(out, "index.json")
    if os.path.exists(ipath):
        old = json.load(open(ipath))
        if old["row_order_sha256"] != index["row_order_sha256"]:
            raise SystemExit(f"{ipath} exists with another row order (other tracklets or crops); delete it to re-export")
    common.save_json(index, ipath, indent=None)
    np.save(os.path.join(out, f"{model}.npy"), np.concatenate(E).astype(np.float32))
    common.save_json(dict(model=model, label=label, embedder={k: v for k, v in emb_cfg.items() if k != "checkpoint"},
                          repo=emb_cfg.get("repo"), revision=emb_cfg.get("revision"), device=emb_cfg.get("device"),
                          dtype="float16" if emb_cfg.get("fp16") else "float32", batch=emb_cfg.get("batch"),
                          row_order_sha256=index["row_order_sha256"], rows=int(sum(len(e) for e in E)),
                          exported_utc=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          source=source, git=git_state()), os.path.join(out, f"{model}.json"))
    print(f"export {name} {model}: {len(tracklets)} tracklets, {sum(len(e) for e in E)} crop embeddings"
          + (f", max |dev| from index {source['max_abs_dev_from_index_embeddings']:.2e}" if "max_abs_dev_from_index_embeddings" in source else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--set", required=True, choices=sorted(common.PIPE_SETS))
    p.add_argument("--rebuild", action="store_true")
    p = sub.add_parser("gt-crops")
    p.add_argument("--set", required=True, choices=sorted(common.GT_SETS))
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("gt-embed")
    p.add_argument("--set", required=True, choices=sorted(common.GT_SETS))
    p = sub.add_parser("export")
    p.add_argument("--set", required=True, choices=sorted({**common.PIPE_SETS, **common.GT_SETS}))
    for name, sp in sub.choices.items():
        if name != "gt-crops":
            sp.add_argument("--embedder", required=True, choices=common.EMBEDDERS)
            sp.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint (default: $VS_CHECKPOINT)")
            sp.add_argument("--checkpoint-sha256", default=None,
                            help="accept this fine-tuned checkpoint instead of #11's (full whole-file SHA-256, listed in "
                                 "common.FINETUNED_CHECKPOINTS); labels the run, e.g. ft_6966558f")
    args = ap.parse_args()
    {"index": cmd_index, "gt-crops": cmd_gt_crops, "gt-embed": cmd_gt_embed, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
