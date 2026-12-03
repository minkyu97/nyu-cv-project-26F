"""Search accuracy and index metrics of every detector x tracker combination on S02, the selection rule, the GT reference
row and the sensitivity to the crop setting. CPU only: reads the indexes (build_indexes.py), their stage caches and the
query embeddings (queries.py); imports neither torch nor ultralytics.

Photo search (primary). Queries: one per GT tracklet (450), the crop of its largest GT box (queries.py), identical for
every combination. Gallery: all sightings of the index in the other cameras, unlabelled ones included as distractors. A
sighting is correct if its GT label (gt_labels.json) is the query's vehicle. A query whose vehicle has no correct sighting
in the gallery scores AP = 0, Rank-1 = 0 and Recall@5 = 0 and is never dropped. Metrics: mAP (primary), Rank-1, Recall@5.

Linking (secondary, not used for the choice). Each labelled sighting is a query against the sightings of the other
cameras; as in experiments/crop_selection, queries without a correct sighting in another camera are left out, so the
query set differs between combinations.

Uncertainty. 1000 bootstrap resamples of the 145 GT vehicles of S02 (seed 0); a resample keeps all queries of each drawn
vehicle (each query weighted by the number of draws of its vehicle). The same resamples serve every combination, so
differences are paired. 95 % percentile intervals; a difference is significant when its interval excludes zero.

Selection rule: see RULE. It was written into this file before any search result was computed; the repository history does
not show this order. results/eval_first_run.json is the unchanged output of the first evaluation run, and every run checks
that the photo-search results and the rule's outcome still equal it (first_run_check).

Property of the primary metric: the AP of a query is normalised by the correct sightings present in the index. A GT tracklet
of the query's vehicle that the index misses in one camera is therefore not penalised as long as another camera has a
correct sighting; only a query without any correct sighting scores 0.

Index metrics (to explain differences, not to choose): sightings, with / without a GT label, GT tracklets covered (a GT
tracklet (camera, vehicle) is covered if a sighting of that camera carries that label), sightings per covered GT tracklet,
merged sightings (MERGE_RULE), raw tracks, build time per stage and detection speed (results/builds.json).

Crop sensitivity: photo-search mAP of the 9 primary combinations with (a) 5 and (b) 10 evenly spaced candidate crops,
area-weighted, from the cached candidate embeddings, next to the index setting (10 largest, area-weighted).

Diagnostics added after the first evaluation (to explain differences; they change no result and not the rule):
  box alignment  IoU of every sighting box (the tracker's Kalman-filtered box, from which the crops are cut) with the best
                 matching detection of the same frame (the detections the tracker received), the absolute difference of their
                 log aspect ratios, |log(w/h) - log(w'/h')|, where that IoU >= 0.5, and the IoU of labelled sightings with the GT box
                 of their vehicle on the frames where they are matched to it
  duplicates     unlabelled sightings that repeat a labelled sighting of the same camera: box IoU >= DUP_IOU with one
                 labelled sighting on at least DUP_SHARE of the unlabelled sighting's frames
  rule per crop setting  the selection rule applied with each crop setting instead of the index setting (observation)
  uncovered      length (GT boxes) and camera of the GT tracklets that no sighting covers

Supplementary photo-search metrics added after the first results (they do not replace the primary metric or the rule's
outcome; the rule is applied under each of them as an observation). Relevant set of a query: its vehicle's GT tracklets in
the other cameras (n_other). Rank-1 and Recall@5 are the same as for the primary metric under both.
  A   GT-tracklet-normalised AP: a GT tracklet is retrieved at the rank of its first correct sighting; later sightings of the
      same GT tracklet are removed from the ranking (neither a hit nor a miss); a GT tracklet without any sighting is never
      retrieved. AP = sum of the precision at each retrieved GT tracklet / n_other.
  B   fragments kept as positives: every correct sighting is a positive, ranked as in the primary metric, and the number of
      the vehicle's other-camera GT tracklets without any sighting is added to the denominator.
  B'  a variant of B (kept for comparison): as B, but divided by max(correct sightings, n_other), so that extra
      fragments can offset a missed GT tracklet.
GT reference gap with metric A, per combination: total = A(index) - A(reference); ranking loss = A(index) - A(reference
restricted to the GT tracklets the index covers); coverage loss = A(restricted reference) - A(reference).

  uv run python evaluate.py          # -> results/eval.json, results/per_query_ap.json
"""
import argparse
import collections
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau, spearmanr

import common
from vehicle_search import config, crops, dataset, gt, track
from vehicle_search.index import load_index

RULE = ("1. Among the 9 primary combinations, take those whose photo-search mAP is not significantly below the best one "
        "(the upper end of the 95 % interval of the paired difference to the best is >= 0). "
        "2. If the baseline (yolo26x + bytetrack without extra NMS) is among them, choose the baseline. "
        "3. Otherwise prefer yolo26x over rtdetrv2_r50, then the tracker with the highest photo-search mAP.")
MERGE_MIN_FRAMES, MERGE_MIN_SHARE = 10, 0.10
MERGE_RULE = ("a sighting is merged if at least two different GT vehicles are each matched to it on at least "
              f"max({MERGE_MIN_FRAMES}, {MERGE_MIN_SHARE:.0%} of its frames) frames; matches are the per-frame one-to-one "
              f"assignments between the camera's tracklet boxes and GT boxes (Hungarian algorithm on IoU, IoU >= {gt.IOU_THR}), "
              "i.e. the matches from which the GT labels are voted")
DUP_IOU, DUP_SHARE = 0.5, 0.5
NEAR_ZERO = 0.001  # an interval bound this close to zero: the significance mark is not robust to the resampling
SUPPLEMENTARY = ("A", "B", "B_max")
ORDER_NOTE = ("The rule was written into evaluate.py before any search result was computed; the repository history does not "
              "show this order. results/eval_first_run.json is the unchanged output of the first evaluation run.")
CROP_SETTINGS = {"largest_k10_area": ("largest", 10), "uniform_k5_area": ("uniform", 5), "uniform_k10_area": ("uniform", 10)}
INDEX_SETTING = "largest_k10_area"


# ── metrics ─────────────────────────────────────────────────────────────────────────────────────────────────────
def rank_metrics(S, qcam, qgid, gcam, glab, drop_unmatched):
    """Per-query AP, Rank-1, Recall@5 and whether a correct sighting exists in another camera. Queries without one get
    0 / 0 / 0 (drop_unmatched=False) or are left out (drop_unmatched=True; `kept` marks the queries returned)."""
    ap_, r1, r5, has = [], [], [], []
    for i in range(S.shape[0]):
        v = np.where(gcam != qcam[i])[0]
        pos = glab[v] == qgid[i]
        has.append(bool(pos.any()))
        if not pos.any():
            ap_.append(0.0)
            r1.append(0.0)
            r5.append(0.0)
            continue
        hits = pos[np.argsort(-S[i, v], kind="stable")]
        rk = np.where(hits)[0] + 1
        ap_.append(float(np.mean(np.arange(1, len(rk) + 1) / rk)))
        r1.append(float(hits[0]))
        r5.append(float(hits[:5].any()))
    out = dict(ap=np.array(ap_), r1=np.array(r1), r5=np.array(r5), has=np.array(has))
    if drop_unmatched:
        keep = out["has"]
        out = {k: v[keep] for k, v in out.items()}
        out["kept"] = keep
    return out


def wmean(x, W):
    return (W @ x) / W.sum(1)


def ci(x, W):
    m = wmean(x, W)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarise(r, W):
    return dict(n=int(len(r["ap"])), mAP=float(r["ap"].mean()), mAP_ci=ci(r["ap"], W), R1=float(r["r1"].mean()), R1_ci=ci(r["r1"], W),
                R5=float(r["r5"].mean()), R5_ci=ci(r["r5"], W))


def diff_ci(a, b, W):
    """Paired difference mean(a) - mean(b) on the same resamples -> dict(diff, ci=[low, high], significant, near_zero)."""
    d = wmean(a - b, W)
    out = dict(diff=float(a.mean() - b.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    out["significant"] = significant(out)
    out["near_zero"] = bool(min(abs(out["ci"][0]), abs(out["ci"][1])) < NEAR_ZERO)
    return out


def significant(d):
    """The 95 % interval excludes zero."""
    return bool(d["ci"][0] > 0 or d["ci"][1] < 0)


def supplementary_ap(S, qcam, qgid, gcam, glab, n_other):
    """Per-query AP under the supplementary metrics A, B and B_max (module docstring), and whether the query's vehicle has a
    GT tracklet in another camera without any sighting."""
    out = {k: [] for k in SUPPLEMENTARY + ("uncovered",)}
    for i in range(S.shape[0]):
        v = np.where(gcam != qcam[i])[0]
        o = v[np.argsort(-S[i, v], kind="stable")]  # the ranking of the primary metric
        pos, pc = glab[o] == qgid[i], gcam[o]
        first = np.zeros(len(o), bool)  # first correct sighting of each GT tracklet (camera) of the vehicle
        first[np.where(pos)[0][np.unique(pc[pos], return_index=True)[1]]] = True
        missing = n_other[i] - int(first.sum())
        hits = first[~pos | first]  # later sightings of a GT tracklet already retrieved are removed
        rk = np.where(hits)[0] + 1
        out["A"].append(float(np.sum(np.arange(1, len(rk) + 1) / rk) / n_other[i]))
        rk = np.where(pos)[0] + 1
        prec = float(np.sum(np.arange(1, len(rk) + 1) / rk))
        out["B"].append(prec / (len(rk) + missing))
        out["B_max"].append(prec / max(len(rk), n_other[i]))
        out["uncovered"].append(missing > 0)
    return {k: np.array(v) for k, v in out.items()}


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_combination(c, cache_dir):
    """Index, labels and the candidate crops / embeddings of the stage caches it was built from."""
    path = common.index_dir(c)
    idx = load_index(path)
    labels = json.load(open(os.path.join(path, "gt_labels.json")))["labels"]
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    cam = np.array([s["camera"] for s in idx.sightings])
    keys = idx.manifest["cache_keys"]
    stage = {}
    for cm in sorted(set(cam)):
        with np.load(os.path.join(cache_dir, "crops", keys["crops"], f"{common.SCENARIO}_{cm}.npz")) as z:
            cr = {k: z[k] for k in ("tid", "kind", "box")}  # the JPEG bytes are not read
        with np.load(os.path.join(cache_dir, "embeddings", keys["embeddings"], f"{common.SCENARIO}_{cm}.npz")) as z:
            emb = z["emb"]
        with np.load(os.path.join(cache_dir, "tracklets", keys["tracklets"], f"{common.SCENARIO}_{cm}.npz")) as z:
            rows = z["rows"]
        stage[cm] = (cr, emb, rows)
    return idx, lab, cam, stage


def reaggregate(idx, cam, stage, method, k):
    """Sighting embeddings from the cached candidate embeddings with another selection (area-weighted), exactly as the
    build does for the index (build_index, step 6)."""
    E = []
    for s in idx.sightings:
        cr, emb, _ = stage[s["camera"]]
        cand = np.where(cr["kind"] == crops.CANDIDATE)[0]
        i = np.where(cr["tid"][cand] == s["track_id"])[0]
        area = cr["box"][cand[i], 2] * cr["box"][cand[i], 3]
        sel = crops.select(area, method, k)
        E.append(crops.aggregate(emb[i[sel]], area[sel], "area"))
    return np.array(E, np.float32)


def gt_votes(trs, gt_rows, iou_thr=gt.IOU_THR):
    """Per-frame Hungarian matches between tracklet boxes and GT boxes (the matching of vehicle_search.gt.gt_labels)
    -> {tid: Counter(GT id -> matched frames)}"""
    gt_by_f, by_f = collections.defaultdict(list), collections.defaultdict(list)
    for r in gt_rows:
        gt_by_f[int(r[0])].append(r)
    for tid, t in trs.items():
        for r in t:
            by_f[int(r[0])].append((tid, r))
    votes = collections.defaultdict(collections.Counter)
    ious = collections.defaultdict(list)  # (tid, GT id) -> IoU of each matched frame
    for f, items in by_f.items():
        if f not in gt_by_f:
            continue
        gf, pf = np.array(gt_by_f[f]), np.array([r for _, r in items])
        m = gt.iou_matrix(pf[:, 2:6], gf[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_thr:
                votes[items[i][0]][int(gf[j, 1])] += 1
                ious[(items[i][0], int(gf[j, 1]))].append(m[i, j])
    return votes, ious


def label_from_votes(t, v, span):
    """The labelling rule of vehicle_search.gt.gt_labels applied to the votes of one tracklet."""
    gid, cnt = v.most_common(1)[0] if v else (-1, 0)
    if gid >= 0:
        inside = int(((t[:, 0] >= span[gid][0]) & (t[:, 0] <= span[gid][1])).sum())
        gid = gid if cnt >= max(3, 0.5 * inside) else -1
    return int(gid)


def frame_boxes(rows, cols):
    """rows sorted or not -> {frame: rows[:, cols] of that frame}"""
    out = collections.defaultdict(list)
    for r in rows:
        out[int(r[0])].append(r[cols])
    return {f: np.array(v) for f, v in out.items()}


def box_alignment(stage, dets):
    """IoU of every sighting box with the best detection of its frame, and |log aspect ratio difference| where IoU >= 0.5."""
    ious, dar = [], []
    for cm, (_, _, rows) in stage.items():
        d = frame_boxes(dets[cm], slice(1, 5))
        for f, b in frame_boxes(rows, slice(2, 6)).items():
            if f not in d:
                ious.extend([0.0] * len(b))
                continue
            m = gt.iou_matrix(b, d[f])
            j = m.argmax(1)
            best = m[np.arange(len(b)), j]
            ious.extend(best.tolist())
            ok = best >= 0.5
            dar.extend(np.abs(np.log(b[ok, 2] / b[ok, 3]) - np.log(d[f][j[ok], 2] / d[f][j[ok], 3])).tolist())
    ious, dar = np.array(ious), np.array(dar)
    return dict(sighting_boxes=int(len(ious)), iou_to_detection_median=float(np.median(ious)), iou_to_detection_mean=float(ious.mean()),
                share_iou_to_detection_below_0_8=float(np.mean(ious < 0.8)), log_aspect_diff_median=float(np.median(dar)),
                log_aspect_diff_p90=float(np.percentile(dar, 90)))


def duplicates(idx, lab, cam, stage):
    """Unlabelled sightings that repeat a labelled sighting of the same camera (box IoU >= DUP_IOU on >= DUP_SHARE of frames)."""
    n = 0
    for cm, (_, _, rows) in stage.items():
        ids = {idx.sightings[i]["track_id"]: lab[i] for i in np.where(cam == cm)[0]}
        labelled = rows[np.isin(rows[:, 1], [t for t, g in ids.items() if g >= 0])]
        lb = frame_boxes(labelled, slice(1, 6))  # [tid, x, y, w, h]
        for tid in [t for t, g in ids.items() if g < 0]:
            t = rows[rows[:, 1] == tid]
            hits = collections.Counter()
            for r in t:
                f = int(r[0])
                if f in lb:
                    m = gt.iou_matrix(r[None, 2:6], lb[f][:, 1:5])[0]
                    for k in np.where(m >= DUP_IOU)[0]:
                        hits[int(lb[f][k, 0])] += 1
            if hits and max(hits.values()) >= DUP_SHARE * len(t):
                n += 1
    return n


def uncovered(covered, gts):
    """GT tracklets that no sighting carries: count, length (GT boxes) and camera."""
    n = {(cm, int(i)): int((g[:, 1] == i).sum()) for cm, g in gts.items() for i in np.unique(g[:, 1])}
    u = [v for k, v in n.items() if k not in covered]
    return dict(count=len(u), frames_median=float(np.median(u)) if u else None, shorter_than_10_frames=int(sum(v < 10 for v in u)),
                per_camera=dict(sorted(collections.Counter(k[0] for k in n if k not in covered).items())),
                all_gt_tracklets_shorter_than_10_frames=int(sum(v < 10 for v in n.values())), covered_frames_median=float(np.median(
                    [v for k, v in n.items() if k in covered])))


def index_metrics(idx, lab, cam, stage, gts, n_gt_tracklets, dets):
    covered = {(c, int(g)) for c, g in zip(cam, lab) if g >= 0}
    merged, merged_lab, n_ids, relabel_mismatch, gt_iou = 0, 0, collections.Counter(), 0, []
    for cm, (_, _, rows) in stage.items():
        trs = {int(t): rows[rows[:, 1] == t] for t in np.unique(rows[:, 1])}
        votes, ious = gt_votes(trs, gts[cm])
        g = gts[cm]
        span = {int(i): (g[g[:, 1] == i, 0].min(), g[g[:, 1] == i, 0].max()) for i in np.unique(g[:, 1])}
        for i in np.where(cam == cm)[0]:
            tid = idx.sightings[i]["track_id"]
            t, v = trs[tid], votes[tid]
            relabel_mismatch += int(label_from_votes(t, v, span) != lab[i])
            if lab[i] >= 0:
                gt_iou.extend(ious[(tid, int(lab[i]))])
            need = max(MERGE_MIN_FRAMES, MERGE_MIN_SHARE * len(t))
            k = sum(1 for n in v.values() if n >= need)
            n_ids[min(k, 3)] += 1
            if k >= 2:
                merged += 1
                merged_lab += int(lab[i] >= 0)
    m = idx.manifest
    n, nl = len(lab), int((lab >= 0).sum())
    return dict(sightings=n, labelled=nl, unlabelled=n - nl, unlabelled_share=(n - nl) / n, raw_tracks=m["counts"]["tracks"],
                tracklets=m["counts"]["tracklets"], tracklets_without_crops=m["counts"]["tracklets_without_crops"],
                gt_tracklets_covered=len(covered), gt_tracklets=n_gt_tracklets, coverage=len(covered) / n_gt_tracklets,
                gt_tracklets_not_covered=uncovered(covered, gts),
                sightings_per_covered_gt_tracklet=nl / max(len(covered), 1), merged=merged, merged_labelled=merged_lab,
                merged_share=merged / n, sightings_by_substantial_gt_vehicles={str(k) if k < 3 else "3+": int(v) for k, v in sorted(n_ids.items())},
                frames_per_sighting_median=float(np.median([s["num_detections"] for s in idx.sightings])),
                label_recomputation_mismatches=relabel_mismatch, per_camera={x["camera"]: dict(tracks=x["tracks"], sightings=x["sightings"])
                                                                            for x in m["cameras"]},
                diagnostics=dict(box_alignment=box_alignment(stage, dets), iou_to_own_gt_median=float(np.median(gt_iou)),
                                 unlabelled_duplicating_a_labelled_sighting=duplicates(idx, lab, cam, stage)))


def timing(builds, c):
    """Wall time per stage of the combination's build; detection from the build that computed the detector's detections."""
    b = builds[common.name(c)]
    ncam = b["counts"]["cameras"]
    det = next((x for x in builds.values() if x["detector"] == c[0] and x["stages"]["detections"]["cameras_computed"] == ncam), None)
    own = ("tracks", "tracklets", "crops", "embeddings")
    incomplete = [k for k in own if b["stages"][k]["cameras_computed"] != ncam]
    if det is None or incomplete:  # a stage read from the cache in every recorded build: its time is not a build time
        return dict(complete=False, detection_measured=det is not None, stages_read_from_cache=incomplete)
    st = {k: v["seconds"] for k, v in b["stages"].items()}
    det_s = det["stages"]["detections"]["seconds"]
    pc = sorted(det["per_camera"]["detections"].items())
    later = pc[1:]  # the model is loaded while the first camera is processed
    frames_later = sum(int(v["detail"].split("frames ")[1].split("-")[1]) - int(v["detail"].split("frames ")[1].split("-")[0]) + 1 for _, v in later)
    rest = sum(v for k, v in st.items() if k != "detections")
    emb_cam = sum(v["seconds"] for v in b["per_camera"].get("embeddings", {}).values())
    return dict(complete=True, detection_seconds=det_s, detection_from=det["combination"], frames=det["frames"], detection_fps=det["frames"] / det_s,
                detection_fps_after_first_camera=frames_later / sum(v["seconds"] for _, v in later), tracking_seconds=st["tracks"],
                filter_seconds=st["tracklets"],
                crops_seconds=st["crops"], embedding_seconds=st["embeddings"], index_seconds=st["index"],
                embedding_crops_per_second=_candidates(b) / emb_cam if emb_cam else None,
                seconds_after_detection=rest, total_seconds=det_s + rest, gpu_detection=det["gpu"]["detection"], gpu_embedding=b["gpu"]["embedding"],
                stages_computed={k: v["cameras_computed"] for k, v in b["stages"].items()})


def gt_gallery(Z, method, k):
    """Reference gallery: one embedding per GT tracklet from its candidate crops (queries.py), selected and aggregated as in
    the indexes -> (embeddings, camera, vehicle) in sorted (camera, vehicle) order."""
    groups = collections.defaultdict(list)
    for i, key in enumerate(zip(Z["g_cam"].tolist(), Z["g_gid"].tolist())):
        groups[key].append(i)
    keys = sorted(groups)
    E = []
    for key in keys:
        i = np.array(sorted(groups[key], key=lambda j: Z["g_frame"][j]))
        area = Z["g_box"][i, 2] * Z["g_box"][i, 3]
        sel = crops.select(area, method, k)
        E.append(crops.aggregate(Z["g_emb"][i[sel]], area[sel], "area"))
    return np.array(E, np.float32), np.array([k[0] for k in keys]), np.array([k[1] for k in keys])


def _candidates(b):
    return sum(int(v["detail"].split()[0]) for v in b["per_camera"]["embeddings"].values())  # "<n> crops"


# ── main ────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    cfg = common.build_config(common.BASELINE, "unused.pt")
    root, cache_dir = config.project_path(cfg["paths"]["dataset"]), common.CACHE
    cams = dataset.cameras(root, common.SCENARIO)
    gts = {cm: dataset.load_gt(root, common.SCENARIO, cm) for cm in cams}
    gt_tracklets = sorted({(cm, int(g)) for cm in cams for g in np.unique(gts[cm][:, 1])})
    vehicles = np.array(sorted({g for _, g in gt_tracklets}))
    builds = common.load_json("builds.json")
    qmeta = common.load_json("queries.json")
    Z = dict(np.load(os.path.join(cache_dir, "queries", f"{common.SCENARIO}.npz")))
    Q, qcam, qgid = Z["q_emb"], Z["q_cam"], Z["q_gid"]
    assert len(Q) == len(gt_tracklets) == 450 and len(vehicles) == 145, (len(Q), len(gt_tracklets), len(vehicles))
    assert sorted(zip(qcam.tolist(), qgid.tolist())) == gt_tracklets

    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(vehicles), np.full(len(vehicles), 1.0 / len(vehicles)), size=args.boot).astype(np.float64)
    vpos = {int(v): i for i, v in enumerate(vehicles)}

    def weights(gids):
        return counts[:, [vpos[int(g)] for g in gids]]
    W = weights(qgid)

    cams_of = collections.defaultdict(set)
    for cm, g in gt_tracklets:
        cams_of[g].add(cm)
    n_other = np.array([len(cams_of[int(g)] - {c}) for c, g in zip(qcam, qgid)])  # the vehicle's GT tracklets in other cameras
    assert n_other.min() >= 1
    E_ref, rcam, rgid = gt_gallery(Z, *CROP_SETTINGS[INDEX_SETTING])

    res = dict(scenario=common.SCENARIO, boot=args.boot, seed=0, vehicles=int(len(vehicles)), gt_tracklets=len(gt_tracklets), queries=int(len(Q)),
               selection_rule=dict(text=RULE, order=ORDER_NOTE), merge_rule=MERGE_RULE,
               primary=[common.name(c) for c in common.PRIMARY], secondary=[common.name(c) for c in common.SECONDARY],
               baseline=common.name(common.BASELINE), photo_search={}, linking={}, index={}, timing={}, crop_sensitivity={},
               supplementary={}, gt_reference={})
    per_q = dict(queries=[dict(camera=str(c), vehicle=int(g)) for c, g in zip(qcam, qgid)], photo_search={}, supplementary={},
                 crop_sensitivity={}, gt_reference={})
    AP = {}
    SAP = {m: {} for m in SUPPLEMENTARY + ("A_restricted_reference",)}
    det_cache = {}

    # embedder of the queries = embedder of every index
    q_emb = {k: qmeta["embedder"][k] for k in ("name", "checkpoint_sha256", "fp16", "batch", "device", "input_size")}
    for c in common.ALL:
        n = common.name(c)
        if not os.path.exists(os.path.join(common.index_dir(c), "manifest.json")):
            raise SystemExit(f"index of {n} is missing; run build_indexes.py first")
        idx, lab, cam, stage = load_combination(c, cache_dir)
        if (c[0], c[1]) not in det_cache:  # the detections the tracker received (after the NMS, if any)
            dk = idx.manifest["cache_keys"]["detections"]
            det_cache[(c[0], c[1])] = {}
            for cm in stage:
                with np.load(os.path.join(cache_dir, "detections", dk, f"{common.SCENARIO}_{cm}.npz")) as z:
                    d = z["rows"]
                det_cache[(c[0], c[1])][cm] = track.apply_nms(d, common.NMS_IOU) if c[1] else d
        e = idx.manifest["config"]["embedder"]
        assert {k: e[k] for k in q_emb} == q_emb, (n, e, q_emb)
        G = idx.embeddings
        # photo search
        S = Q @ G.T
        r = rank_metrics(S, qcam, qgid, cam, lab, drop_unmatched=False)
        AP[n] = r["ap"]
        s = summarise(r, W)
        s["queries_without_correct"] = int((~r["has"]).sum())
        s["mAP_queries_with_correct"] = float(r["ap"][r["has"]].mean())
        # supplementary metrics, and metric A against the GT reference restricted to the GT tracklets this index covers
        sup = supplementary_ap(S, qcam, qgid, cam, lab, n_other)
        s["queries_with_an_uncovered_gt_tracklet"] = int(sup["uncovered"].sum())
        for m in SUPPLEMENTARY:
            SAP[m][n] = sup[m]
            per_q["supplementary"][f"{m}/{n}"] = [round(float(x), 6) for x in sup[m]]
        covered = {(cm, int(g)) for cm, g in zip(cam, lab) if g >= 0}
        keep = np.array([(cm, int(g)) in covered for cm, g in zip(rcam, rgid)])
        SAP["A_restricted_reference"][n] = supplementary_ap(Q @ E_ref[keep].T, qcam, qgid, rcam[keep], rgid[keep], n_other)["A"]
        res["photo_search"][n] = s
        per_q["photo_search"][n] = [round(float(x), 6) for x in r["ap"]]
        # linking
        ql = np.where(lab >= 0)[0]
        rl = rank_metrics(G[ql] @ G.T, cam[ql], lab[ql], cam, lab, drop_unmatched=True)
        sl = summarise(rl, weights(lab[ql][rl["kept"]]))
        sl.update(labelled_sightings=int(len(ql)), left_out_without_correct=int((~rl["kept"]).sum()), vehicles=int(len(np.unique(lab[ql][rl["kept"]]))))
        res["linking"][n] = sl
        # index metrics and build time
        res["index"][n] = index_metrics(idx, lab, cam, stage, gts, len(gt_tracklets), det_cache[(c[0], c[1])])
        res["timing"][n] = timing(builds, c)
        # crop sensitivity (primary combinations)
        if c in common.PRIMARY:
            out = {}
            for k, (method, kk) in CROP_SETTINGS.items():
                E = reaggregate(idx, cam, stage, method, kk)
                if k == INDEX_SETTING:  # the index's own embeddings are reproduced from the caches
                    dev = float(np.abs(E - G).max())
                    assert dev < 1e-5, (n, dev)
                    out["index_embeddings_max_abs_deviation"] = dev
                rr = rank_metrics(Q @ E.T, qcam, qgid, cam, lab, drop_unmatched=False)
                AP[(n, k)] = rr["ap"]
                out[k] = dict(mAP=float(rr["ap"].mean()), mAP_ci=ci(rr["ap"], W))
                per_q["crop_sensitivity"][f"{n}/{k}"] = [round(float(x), 6) for x in rr["ap"]]
            for k in CROP_SETTINGS:
                if k != INDEX_SETTING:
                    out[f"{INDEX_SETTING}_minus_{k}"] = diff_ci(AP[(n, INDEX_SETTING)], AP[(n, k)], W)
            res["crop_sensitivity"][n] = out
        print(f"{n}: photo mAP {s['mAP']:.4f} ({s['queries_without_correct']} without correct), linking mAP {sl['mAP']:.4f}, "
              f"sightings {res['index'][n]['sightings']}, merged {res['index'][n]['merged']}", flush=True)

    # paired differences: each combination minus the baseline and minus the best primary combination
    prim = [common.name(c) for c in common.PRIMARY]
    base = common.name(common.BASELINE)
    best = max(prim, key=lambda n: AP[n].mean())
    for n in AP:
        if isinstance(n, str):
            ps = res["photo_search"][n]
            ps["mAP_diff_vs_baseline"] = diff_ci(AP[n], AP[base], W)
            ps["mAP_diff_vs_best"] = diff_ci(AP[n], AP[best], W)
    for c in common.SECONDARY:  # the effect of the NMS: no NMS minus NMS at IoU 0.40, same detector and tracker
        n = common.name(c)
        res["photo_search"][n]["mAP_diff_vs_nms"] = diff_ci(AP[n], AP[common.name((c[0], True, c[2]))], W)
    n = common.name((common.BASELINE[0], True, common.BASELINE[2]))
    res["photo_search"][base]["mAP_diff_vs_nms"] = diff_ci(AP[base], AP[n], W)

    # selection rule
    def rule(ap_of):
        b = max(prim, key=lambda n: ap_of(n).mean())
        ok = [n for n in prim if diff_ci(ap_of(n), ap_of(b), W)["ci"][1] >= 0]
        if base in ok:
            return dict(best=b, not_significantly_below_best=ok, baseline_among_them=True, step_applied=2, chosen=base)
        pool = [n for n in ok if common.parse(n)[0] == "yolo26x"] or ok
        return dict(best=b, not_significantly_below_best=ok, baseline_among_them=False, step_applied=3,
                    chosen=max(pool, key=lambda n: ap_of(n).mean()))
    res["selection_rule"].update(rule(lambda n: AP[n]))
    assert res["selection_rule"]["best"] == best
    print("rule:", res["selection_rule"])

    # crop sensitivity: ranking of the primary combinations under each crop setting
    ranks = {k: [n for n in sorted(prim, key=lambda n: -res["crop_sensitivity"][n][k]["mAP"])] for k in CROP_SETTINGS}
    res["crop_sensitivity"]["ranking"] = ranks
    for k in CROP_SETTINGS:
        if k != INDEX_SETTING:
            a = [ranks[INDEX_SETTING].index(n) for n in prim]
            b = [ranks[k].index(n) for n in prim]
            res["crop_sensitivity"][f"kendall_tau_{INDEX_SETTING}_vs_{k}"] = float(kendalltau(a, b).statistic)
    res["crop_sensitivity"]["rule_under_each_setting"] = {k: rule(lambda n, k=k: AP[(n, k)]) for k in CROP_SETTINGS}

    # supplementary metrics (added after the first results): results, paired differences and the rule under each
    sec = {common.name(c): common.name((c[0], True, c[2])) for c in common.SECONDARY + (common.BASELINE,)}
    cover = {n: res["index"][n]["gt_tracklets_covered"] for n in prim}
    for m in SUPPLEMENTARY:
        bm = max(prim, key=lambda n: SAP[m][n].mean())
        out = {}
        for n, x in SAP[m].items():
            o = dict(mAP=float(x.mean()), mAP_ci=ci(x, W), mAP_diff_vs_baseline=diff_ci(x, SAP[m][base], W),
                     mAP_diff_vs_best=diff_ci(x, SAP[m][bm], W))
            if n in sec:
                o["mAP_diff_vs_nms"] = diff_ci(x, SAP[m][sec[n]], W)
            out[n] = o
        rho = spearmanr([cover[n] for n in prim], [SAP[m][n].mean() for n in prim]).statistic
        res["supplementary"][m] = dict(results=out, rule=rule(lambda n, m=m: SAP[m][n]),
                                       spearman_coverage_vs_mAP_primary=float(rho))
    res["supplementary"]["added_after_first_results"] = True
    res["supplementary"]["spearman_coverage_vs_mAP_primary_metric"] = float(
        spearmanr([cover[n] for n in prim], [AP[n].mean() for n in prim]).statistic)

    # GT reference: the same queries against a gallery built from the GT tracklets (same crops, embedder, selection)
    ref = dict(gallery_tracklets=len(rgid))
    for k, (method, kk) in CROP_SETTINGS.items():
        E, gcam, ggid = gt_gallery(Z, method, kk)
        r = rank_metrics(Q @ E.T, qcam, qgid, gcam, ggid, drop_unmatched=False)
        AP[("gt", k)] = r["ap"]
        s = summarise(r, W)
        s["queries_without_correct"] = int((~r["has"]).sum())
        ref[f"photo_search/{k}"] = s
        per_q["gt_reference"][k] = [round(float(x), 6) for x in r["ap"]]
        if k == INDEX_SETTING:
            rl = rank_metrics(E @ E.T, gcam, ggid, gcam, ggid, drop_unmatched=True)
            ref["linking"] = summarise(rl, weights(ggid[rl["kept"]]))
    chosen, A_ref = res["selection_rule"]["chosen"], AP[("gt", INDEX_SETTING)]
    # every GT tracklet is one gallery entry, so metric A of the reference equals its primary metric
    assert np.allclose(supplementary_ap(Q @ E_ref.T, qcam, qgid, rcam, rgid, n_other)["A"], A_ref)
    ref["rule_choice"] = chosen
    ref["photo_search_diff_rule_choice_minus_reference"] = diff_ci(AP[chosen], A_ref, W)
    ref["photo_search_diff_baseline_minus_reference"] = diff_ci(AP[base], A_ref, W)
    # gap with metric A, split into the ranking loss (against the reference restricted to the GT tracklets the index covers)
    # and the coverage loss (restricted reference against the full reference)
    ref["metric_A_gap"] = {n: dict(index=float(SAP["A"][n].mean()), restricted_reference=float(SAP["A_restricted_reference"][n].mean()),
                                   reference=float(A_ref.mean()), total=diff_ci(SAP["A"][n], A_ref, W),
                                   ranking_loss=diff_ci(SAP["A"][n], SAP["A_restricted_reference"][n], W),
                                   coverage_loss=diff_ci(SAP["A_restricted_reference"][n], A_ref, W)) for n in AP if isinstance(n, str)}
    # check against the GT-tracklet evaluation of experiments/matching_postprocessing (10 evenly spaced GT crops, longest side
    # 320, query = the largest of them, gallery = their area-weighted mean), whose S02 values for this checkpoint come from the
    # run that produced it (results/checkpoint_records.json)
    pk = list(zip(Z["p_cam"].tolist(), Z["p_gid"].tolist()))
    pg = collections.defaultdict(list)
    for i, key in enumerate(pk):
        pg[key].append(i)
    pkeys = sorted(pg)
    PQ, PG = [], []
    for key in pkeys:
        i = np.array(sorted(pg[key], key=lambda j: Z["p_frame"][j]))
        area = Z["p_box"][i, 2] * Z["p_box"][i, 3]
        PQ.append(Z["p_emb"][i[int(np.argmax(area))]])
        PG.append(crops.aggregate(Z["p_emb"][i], area, "area"))
    PQ, PG = np.array(PQ, np.float32), np.array(PG, np.float32)
    pcam, pgid = np.array([k[0] for k in pkeys]), np.array([k[1] for k in pkeys])
    rp = rank_metrics(PQ @ PG.T, pcam, pgid, pcam, pgid, drop_unmatched=True)
    rec = common.load_json("checkpoint_records.json")["gt_tracklet_evaluation"][common.SCENARIO]  # values of the retraining run
    ref["matching_postprocessing_protocol"] = dict(tracklets=len(pkeys), queries=int(len(rp["ap"])), mAP=float(rp["ap"].mean()),
                                                   R1=float(rp["r1"].mean()), R5=float(rp["r5"].mean()),
                                                   retraining_run=dict(source="results/checkpoint_records.json", **rec))
    res["gt_reference"] = ref
    print("GT reference:", {k: (round(v["mAP"], 4) if isinstance(v, dict) and "mAP" in v else v) for k, v in ref.items()})

    # the photo-search results and the rule's outcome must equal those of the first evaluation run
    first = common.load_json("eval_first_run.json")
    res["first_run_check"] = dict(
        file="results/eval_first_run.json",
        photo_search_identical=all(first["photo_search"][n]["mAP"] == res["photo_search"][n]["mAP"] and
                                   first["photo_search"][n]["mAP_ci"] == res["photo_search"][n]["mAP_ci"] for n in first["photo_search"]),
        linking_identical=all(first["linking"][n]["mAP"] == res["linking"][n]["mAP"] for n in first["linking"]),
        rule_outcome_identical=all(first["selection_rule"][k] == res["selection_rule"][k]
                                   for k in ("best", "not_significantly_below_best", "baseline_among_them", "step_applied", "chosen")))
    assert all(v for k, v in res["first_run_check"].items() if k != "file"), res["first_run_check"]
    print("saved", common.save_json(res, "eval.json"))
    print("saved", common.save_json(per_q, "per_query_ap.json", indent=None))


if __name__ == "__main__":
    main()
