"""Pipeline stages of the index against the GT: the votes of the GT label rule for every sighting, and the stage at which
each GT tracklet that the index does not cover is lost (README, Section 2.4). CPU only.

Inputs: the stage caches the index was built from (detections, raw tracks, tracklets; copied to cache/stages/<stage>/<key>
with the keys of the index manifest), the GT boxes and the ROI masks. Nothing is recomputed except the NMS before tracking
(vehicle_search.track.apply_nms on the cached detections, as the tracker received them) and the tracklet filter's rules,
which are evaluated on the raw tracks to tell why a track was removed.

The label rule is that of vehicle_search.gt.gt_labels (per-frame Hungarian matching on IoU between tracklet and GT boxes,
votes with IoU >= 0.3, majority id kept if it has at least max(3, 50 %) of the tracklet's frames inside the id's annotated
span); label_votes() reproduces it and also returns the votes, and run() checks that it gives the labels of gt_labels.json.

  uv run python stages.py --index <final S05 index>     # -> results/coverage.json
"""
import argparse
import collections
import json
import os

import numpy as np

import common

STAGE_NAMES = ("detections", "tracks", "tracklets")
LABEL_MIN = 3  # the minimum number of votes of the label rule
WHOLE = 0.9  # refinement of "fragmented": one raw track matched to at least this share of the vehicle's GT boxes


def stage_file(manifest, stage, cam):
    key = manifest["cache_keys"][stage]
    d = os.path.join(common.STAGES, stage, key)
    cfg = json.load(open(os.path.join(d, "config.json")))
    if cfg["key"] != key or cfg["stage"] != stage:
        raise SystemExit(f"stage cache {d} does not match the index ({cfg['stage']} {cfg['key']})")
    return os.path.join(d, f"{common.SCENARIO}_{cam}.npz")


def by_track(rows):
    """{track id: rows sorted by frame}, in increasing track id (the order of build_index)."""
    out = {}
    for tid in np.unique(rows[:, 1]) if len(rows) else []:
        r = rows[rows[:, 1] == tid]
        out[int(tid)] = r[np.argsort(r[:, 0], kind="stable")]
    return out


def label_votes(tracklets, gt, iou_thr=None):
    """vehicle_search.gt.gt_labels with its votes: -> ({tid: GT id or -1}, {tid: Counter(GT id -> votes)})."""
    from scipy.optimize import linear_sum_assignment
    from vehicle_search import gt as vgt

    iou_thr = vgt.IOU_THR if iou_thr is None else iou_thr
    gt_by_f, by_f = collections.defaultdict(list), collections.defaultdict(list)
    for r in gt:
        gt_by_f[int(r[0])].append(r)
    for tid, t in tracklets.items():
        for r in t:
            by_f[int(r[0])].append((tid, r))
    votes = collections.defaultdict(collections.Counter)
    for f, items in by_f.items():
        if f not in gt_by_f:
            continue
        gf, pf = np.array(gt_by_f[f]), np.array([r for _, r in items])
        m = vgt.iou_matrix(pf[:, 2:6], gf[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_thr:
                votes[items[i][0]][int(gf[j, 1])] += 1
    span = {int(i): (gt[gt[:, 1] == i, 0].min(), gt[gt[:, 1] == i, 0].max()) for i in np.unique(gt[:, 1])}
    out = {}
    for tid, t in tracklets.items():
        gid, cnt = votes[tid].most_common(1)[0] if votes[tid] else (-1, 0)
        if gid >= 0:
            inside = int(((t[:, 0] >= span[gid][0]) & (t[:, 0] <= span[gid][1])).sum())
            gid = gid if cnt >= max(LABEL_MIN, 0.5 * inside) else -1
        out[tid] = int(gid)
    return out, {tid: votes[tid] for tid in tracklets}


def detection_matches(dets, gt, iou_thr=None):
    """Per-frame Hungarian matching between detections [frame, x, y, w, h, score, cls] and GT boxes -> Counter(GT id ->
    frames with a matching detection at IoU >= iou_thr)."""
    from scipy.optimize import linear_sum_assignment
    from vehicle_search import gt as vgt

    iou_thr = vgt.IOU_THR if iou_thr is None else iou_thr
    out = collections.Counter()
    df = {int(f): dets[dets[:, 0] == f] for f in np.unique(dets[:, 0])}
    for f in np.unique(gt[:, 0]):
        g = gt[gt[:, 0] == f]
        d = df.get(int(f))
        if d is None or not len(d):
            continue
        m = vgt.iou_matrix(d[:, 1:5], g[:, 2:6])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_thr:
                out[int(g[j, 1])] += 1
    return out


def filter_failures(t, roi, min_frames, min_roi_share, min_move):
    """The rules of vehicle_search.tracklets.filter_tracklets that track rows t fail (all of them, not only the first)."""
    H, W = roi.shape
    fail = []
    if len(t) < min_frames:
        fail.append("too_short")
    bx = np.clip((t[:, 2] + t[:, 4] / 2).astype(int), 0, W - 1)
    by = np.clip((t[:, 3] + t[:, 5]).astype(int), 0, H - 1)
    if roi[by, bx].mean() < min_roi_share:
        fail.append("roi_share")
    c = np.stack([t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2], 1)
    if np.linalg.norm(c.max(0) - c.min(0)) < min_move * np.median(t[:, 5]):
        fail.append("static")
    return fail


def camera(idx, root, cam, gt, index_labels):
    """Votes of the sightings of one camera, and the cause for each GT tracklet of the camera that the index misses."""
    from vehicle_search import dataset, track, tracklets

    man = idx.manifest
    flt = man["config"]["filter"]
    roi = dataset.load_roi(root, common.SCENARIO, cam)
    with np.load(stage_file(man, "tracklets", cam)) as z:
        kept = by_track(z["rows"])
    with np.load(stage_file(man, "tracks", cam)) as z:
        raw = by_track(z["rows"])
    with np.load(stage_file(man, "detections", cam)) as z:
        dets = z["rows"]
    nms = man["config"]["nms"]
    if nms["enabled"] and len(dets):
        dets = track.apply_nms(dets, nms["iou"])  # on the cached rows, as track.track_camera applies it
    dets = dets.astype(np.float64)
    # the index's labels, reproduced from the kept tracklets; the filter, reproduced from the raw tracks
    lab_kept, votes_kept = label_votes(kept, gt)
    sid = {tid: f"{common.SCENARIO}_{cam}_{tid:06d}" for tid in kept}
    mismatch = [s for tid, s in sid.items() if index_labels[s] != lab_kept[tid]]
    if mismatch or set(sid.values()) != {s for s in index_labels if s.startswith(f"{common.SCENARIO}_{cam}_")}:
        raise SystemExit(f"{cam}: the label rule does not reproduce gt_labels.json ({len(mismatch)} differences)")
    refilter = tracklets.filter_tracklets(np.concatenate(list(raw.values())) if raw else np.zeros((0, 8)), roi, **flt)
    if sorted(refilter) != sorted(kept):
        raise SystemExit(f"{cam}: the tracklet filter does not reproduce the cached tracklets")
    lab_raw, votes_raw = label_votes(raw, gt)
    det_m = detection_matches(dets, gt)
    covered = {lab_kept[t] for t in kept if lab_kept[t] >= 0}
    out = []
    for g in np.unique(gt[:, 1]).astype(int):
        rows = gt[gt[:, 1] == g]
        rec = dict(camera=cam, vehicle=int(g), frames=int(len(rows)), covered=g in covered,
                   frames_with_detection=int(det_m.get(g, 0)),
                   longest_side_median=float(np.median(np.maximum(rows[:, 4], rows[:, 5]))))
        if rec["covered"]:
            out.append(rec)
            continue
        touching = [t for t in raw if votes_raw[t].get(g, 0) > 0]
        labelled = [t for t in raw if lab_raw[t] == g]
        if det_m.get(g, 0) < LABEL_MIN:
            cause = "not_detected"
            # refinement added after the first results: a GT tracklet with fewer GT boxes than the label rule's minimum
            # cannot be covered whatever the pipeline does
            rec["refined"] = "too_few_gt_boxes" if len(rows) < LABEL_MIN else "not_detected"
        elif not touching:
            cause = "detected_not_tracked"
        elif not labelled:
            best = max(touching, key=lambda t: (votes_raw[t][g], -t))
            span = (rows[:, 0].min(), rows[:, 0].max())
            rec.update(raw_track=best, raw_track_votes=int(votes_raw[best][g]), raw_track_frames=int(len(raw[best])),
                       raw_track_frames_in_span=int(((raw[best][:, 0] >= span[0]) & (raw[best][:, 0] <= span[1])).sum()),
                       raw_track_label=lab_raw[best], raw_track_majority=int(votes_raw[best].most_common(1)[0][0]),
                       raw_track_kept=best in kept)
            cause = "merged" if lab_raw[best] >= 0 else "fragmented"
            if cause == "fragmented":  # refinement added after the first results (README, Section 3.4)
                whole = rec["raw_track_majority"] == g and rec["raw_track_votes"] >= WHOLE * len(rows)
                rec["refined"] = ("label_rule_whole" if whole else "label_rule_partial" if rec["raw_track_majority"] == g
                                  else "label_rule_other_majority")
        elif not any(t in kept for t in labelled):
            longest = max(labelled, key=lambda t: (len(raw[t]), -t))
            rec.update(raw_track=longest, raw_track_frames=int(len(raw[longest])),
                       filter_failures=filter_failures(raw[longest], roi, **flt))
            cause = "filtered"
        else:
            cause = "label_lost"
        rec["cause"] = cause
        out.append(rec)
    votes = {sid[t]: {int(k): int(v) for k, v in votes_kept[t].items()} for t in kept}
    return out, votes


def run(D):
    """-> (records of every GT tracklet, {sighting id: {GT id: votes}})"""
    labels = dict(zip(D["sid"].tolist(), D["lab"].tolist()))
    recs, votes = [], {}
    for cam in D["cams"]:
        r, v = camera(D["idx"], D["root"], cam, D["gt"][cam], labels)
        recs += r
        votes.update(v)
        print(cam, sum(not x["covered"] for x in r), "uncovered of", len(r), flush=True)
    return recs, votes


CAUSES = ("not_detected", "detected_not_tracked", "merged", "fragmented", "filtered", "label_lost")


def summarise(recs, D):
    unc = [r for r in recs if not r["covered"]]
    out = dict(gt_tracklets=len(recs), covered=len(recs) - len(unc), uncovered=len(unc), causes={})
    for c in CAUSES:
        rs = [r for r in unc if r["cause"] == c]
        out["causes"][c] = dict(n=len(rs), share=len(rs) / len(unc) if unc else None,
                                shorter_than_10_frames=sum(r["frames"] < 10 for r in rs),
                                frames_median=float(np.median([r["frames"] for r in rs])) if rs else None,
                                longest_side_median=float(np.median([r["longest_side_median"] for r in rs])) if rs else None)
    out["refined"] = dict(collections.Counter(r["refined"] for r in unc if "refined" in r))
    out["index_labels_and_tracklets_reproduced"] = True  # camera() stops otherwise
    frag = [r for r in unc if r["cause"] == "fragmented"]
    out["fragmented_raw_track_kept"] = sum(r["raw_track_kept"] for r in frag)
    out["fragmented_whole_kept"] = sum(r["raw_track_kept"] for r in frag if r["refined"] == "label_rule_whole")
    whole = [r["frames"] / r["raw_track_frames_in_span"] for r in frag if r["refined"] == "label_rule_whole"]
    out["fragmented_whole_gt_share_of_track_frames_in_span_median"] = float(np.median(whole)) if whole else None
    filt = collections.Counter("+".join(r["filter_failures"]) for r in unc if r["cause"] == "filtered")
    out["filter_failures"] = dict(filt.most_common())
    out["uncovered_shorter_than_10_frames"] = sum(r["frames"] < 10 for r in unc)
    out["covered_shorter_than_10_frames"] = sum(r["frames"] < 10 for r in recs if r["covered"])
    out["uncovered_per_camera"] = dict(collections.Counter(r["camera"] for r in unc).most_common())
    out["gt_tracklets_per_camera"] = dict(collections.Counter(r["camera"] for r in recs))
    # the vehicles of the missing queries (no correct sighting in another camera)
    by_v = collections.defaultdict(list)
    for r in recs:
        by_v[r["vehicle"]].append(r)
    miss = []
    for i in range(len(D["Q"])):
        g, c = int(D["qgid"][i]), str(D["qcam"][i])
        others = [r for r in by_v[g] if r["camera"] != c]
        if not any(r["covered"] for r in others):
            miss.append(dict(query=f"{c}/{g}", own_covered=any(r["covered"] for r in by_v[g] if r["camera"] == c),
                             other_gt_tracklets=[{k: r.get(k) for k in ("camera", "frames", "frames_with_detection", "cause",
                                                                         "filter_failures", "raw_track_label")} for r in others]))
    out["missing_queries"] = miss
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    D = common.load(args.index, with_scores=False)
    recs, votes = run(D)
    out = summarise(recs, D)
    out["tracklets"] = [r for r in recs if not r["covered"]]
    print("saved", common.save_json(out, "coverage.json"))
    os.makedirs(common.CACHE, exist_ok=True)
    with open(os.path.join(common.CACHE, "votes.json"), "w") as f:
        json.dump(votes, f)
    print({k: v["n"] for k, v in out["causes"].items()}, out["filter_failures"])


if __name__ == "__main__":
    main()
