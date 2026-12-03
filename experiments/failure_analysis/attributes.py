"""Part 1, automatic attributes of Top-1 errors and of correct Top-1 results on S05 (README, Section 2.4). CPU only.

For every present query of the registered protocol: Q = the query's GT box (in the frame of its largest GT box), C = the
best-ranked correct sighting, W = the best-ranked sighting that is not correct. A Top-1 error is a query whose W ranks above
its C. Attributes: occlusion, size and truncation of Q, C and W (C and W over their 10 embedding frames), the camera
pairs, the score margin s(W) - s(C), the number of correct sightings available, and whether W overlaps the query's vehicle
(at least one vote of the label rule's matching). Error rates per bin with 95 % intervals over the vehicle resamples.

Occlusion of a box = the share of its area covered by the union of the other GT boxes of the same frame and camera
(estimated on a 64 x 64 grid of points inside the box); for a sighting's box, the GT box that overlaps it most is not counted
when their IoU is at least 0.3 (its own vehicle).

  uv run python attributes.py --index <final S05 index>     # needs results/per_query.json -> results/attributes.json
"""
import argparse
import collections
import json
import os

import numpy as np

import common

GRID = 64
# (name, predicate on the value)
OCC_BINS = (("0", lambda x: x == 0), ("above 0 to 0.1", lambda x: (x > 0) & (x <= 0.1)),
            ("above 0.1 to 0.3", lambda x: (x > 0.1) & (x <= 0.3)), ("above 0.3", lambda x: x > 0.3))
SIZE_BINS = (("below 100", lambda x: x < 100), ("100–199", lambda x: (x >= 100) & (x < 200)),
             ("200–399", lambda x: (x >= 200) & (x < 400)), ("400 and above", lambda x: x >= 400))
NCORR_BINS = (("1", lambda x: x == 1), ("2–3", lambda x: (x >= 2) & (x <= 3)), ("4–7", lambda x: (x >= 4) & (x <= 7)),
              ("8 and above", lambda x: x >= 8))
MARGIN_BINS = (("up to 0.01", lambda x: x <= 0.01), ("0.01–0.03", lambda x: (x > 0.01) & (x <= 0.03)),
               ("0.03–0.10", lambda x: (x > 0.03) & (x <= 0.10)), ("above 0.10", lambda x: x > 0.10))


def occluded_share(box, others):
    """Share of xywh box covered by the union of the boxes `others` [n, 4], on a GRID x GRID grid of points."""
    if not len(others):
        return 0.0
    x, y, w, h = box
    gx = x + (np.arange(GRID) + 0.5) * w / GRID
    gy = y + (np.arange(GRID) + 0.5) * h / GRID
    X, Y = np.meshgrid(gx, gy)
    cov = np.zeros(X.shape, bool)
    for ox, oy, ow, oh in others:
        cov |= (X >= ox) & (X < ox + ow) & (Y >= oy) & (Y < oy + oh)
    return float(cov.mean())


def truncated(box, size, tol=2):
    x, y, w, h = box
    W, H = size
    return bool(x <= tol or y <= tol or x + w >= W - tol or y + h >= H - tol)


def gt_by_frame(gt):
    out = collections.defaultdict(list)
    for r in gt:
        out[int(r[0])].append(r)
    return {f: np.array(v) for f, v in out.items()}


def sighting_attributes(D, row, gtf):
    """Mean occlusion, median longest side and truncation (at least half of the frames) over the embedding frames."""
    from vehicle_search import gt as vgt

    s = D["idx"].sightings[row]
    b = D["idx"].boxes(row)
    frames = set(s["embedding_frames"])
    b = b[np.isin(b[:, 0].astype(int), list(frames))]
    occ, size, trunc = [], [], []
    for r in b:
        box = r[1:5]
        g = gtf[s["camera"]].get(int(r[0]), np.zeros((0, 6)))
        others = g[:, 2:6]
        if len(g):
            iou = vgt.iou_matrix(box[None], g[:, 2:6])[0]
            if iou.max() >= vgt.IOU_THR:
                others = np.delete(others, int(np.argmax(iou)), 0)
        occ.append(occluded_share(box, others))
        size.append(max(box[2], box[3]))
        trunc.append(truncated(box, D["frame_size"][s["camera"]]))
    return float(np.mean(occ)), float(np.median(size)), bool(np.mean(trunc) >= 0.5)


def binned(x, bins):
    out = np.full(len(x), "", object)
    for name, pred in bins:
        out[pred(x) & (out == "")] = name
    assert (out != "").all(), "a value outside every bin"
    return out


def rates(values, names, err, present, W):
    """Error rate per bin (share of Top-1 errors among the present queries of the bin), and the distribution of the bins
    among errors and among correct Top-1 results."""
    out = []
    for name in names:
        inb = present & (values == name)
        r = common.share_ci(err & inb, W, inb) if inb.any() else dict(n=0, of=0, share=None, ci=None)
        out.append(dict(bin=str(name), queries=int(inb.sum()), errors=r["n"], error_rate=r["share"], ci=r["ci"],
                        share_of_errors=float((err & inb).sum() / (err & present).sum()),
                        share_of_correct=float((~err & inb).sum() / (~err & present).sum())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    D = common.load(args.index)
    pq = common.load_json("per_query.json")
    R = common.from_columns(pq["registered"])
    votes = json.load(open(os.path.join(common.CACHE, "votes.json")))
    W = common.bootstrap_weights(D)
    n = len(R)
    gtf = {c: gt_by_frame(D["gt"][c]) for c in D["cams"]}
    present = np.array([r["present"] for r in R])
    err = np.array([r["present"] and r["rank"] > 1 for r in R])
    # attributes of every present query
    A = collections.defaultdict(lambda: np.full(n, np.nan, object))
    for i in np.flatnonzero(present):
        c, v = str(D["qcam"][i]), int(D["qgid"][i])
        g = gtf[c][int(D["qframe"][i])]
        own = (g[:, 1] == v) & np.all(np.isclose(g[:, 2:6], D["qbox"][i]), 1)
        assert own.sum() >= 1, (c, v)
        A["occ_Q"][i] = occluded_share(D["qbox"][i], g[~own][:, 2:6])
        A["size_Q"][i] = float(max(D["qbox"][i][2], D["qbox"][i][3]))
        A["trunc_Q"][i] = truncated(D["qbox"][i], D["frame_size"][c])
        for k in ("C", "W"):
            row = R[i][k]
            A[f"occ_{k}"][i], A[f"size_{k}"][i], A[f"trunc_{k}"][i] = sighting_attributes(D, row, gtf)
            A[f"cam_{k}"][i] = str(D["cam"][row])
        A["margin"][i] = R[i]["margin"]
        A["n_correct"][i] = R[i]["n_correct"]
        A["W_overlaps_query_vehicle"][i] = votes[D["sid"][R[i]["W"]]].get(str(v), 0) >= 1
        A["W_cam_has_correct"][i] = bool(((D["cam"] == D["cam"][R[i]["W"]]) & (D["lab"] == v)).any())
    out = dict(present=int(present.sum()), top1_errors=int(err.sum()), bins={}, distributions={})
    for k, bins in (("occ_Q", OCC_BINS), ("occ_C", OCC_BINS), ("occ_W", OCC_BINS), ("size_Q", SIZE_BINS), ("size_C", SIZE_BINS),
                    ("size_W", SIZE_BINS), ("n_correct", NCORR_BINS)):
        x = np.where(present, A[k], -1).astype(float)
        b = np.full(n, "", object)
        b[present] = binned(x[present], bins)
        out["bins"][k] = rates(b, [nm for nm, _ in bins], err, present, W)
    for k in ("trunc_Q", "trunc_C", "trunc_W", "W_overlaps_query_vehicle", "W_cam_has_correct"):
        b = np.array(["yes" if x is True else "no" if x is False else "" for x in A[k]], object)
        out["bins"][k] = rates(b, ["yes", "no"], err, present, W)
    for k in ("cam_Q", "cam_C", "cam_W"):
        b = np.array([str(D["qcam"][i]) if k == "cam_Q" else (A[k][i] if present[i] else "") for i in range(n)], object)
        out["bins"][k] = rates(b, sorted(D["cams"]), err, present, W)
    # score margin: s(W) - s(C) > 0 for errors; for correct Top-1 results the margin is <= 0
    mg = np.array([A["margin"][i] if present[i] else np.nan for i in range(n)], float)
    # |margin| of errors (s(W) - s(C) >= 0) and of correct Top-1 results (s(C) - s(W) >= 0); equal scores counted apart
    for name, sel, sign in (("errors", err, 1), ("correct", ~err & present, -1)):
        x = sign * mg[sel]
        out["distributions"][f"margin_{name}"] = {nm: int(pred(x[x > 0]).sum()) for nm, pred in MARGIN_BINS}
        out["distributions"][f"margin_{name}_equal_scores"] = int((x == 0).sum())
    out["distributions"]["margin_errors_median"] = float(np.median(mg[err]))
    out["distributions"]["margin_correct_median"] = float(np.median(-mg[~err & present]))
    # medians of the continuous attributes in errors and in correct Top-1 results
    for k in ("occ_Q", "occ_C", "occ_W", "size_Q", "size_C", "size_W", "n_correct"):
        x = np.array([A[k][i] if present[i] else np.nan for i in range(n)], float)
        out["distributions"][f"{k}_median"] = dict(errors=float(np.median(x[err])), correct=float(np.median(x[~err & present])))
        out["distributions"][f"{k}_mean"] = dict(errors=float(np.mean(x[err])), correct=float(np.mean(x[~err & present])))
    # camera pairs of the errors: query camera -> camera of the wrong first sighting
    pairs = collections.Counter((str(D["qcam"][i]), A["cam_W"][i]) for i in np.flatnonzero(err))
    out["error_camera_pairs"] = [dict(query=a, wrong=b, errors=k) for (a, b), k in pairs.most_common()]
    allpairs = collections.Counter((str(D["qcam"][i]), A["cam_W"][i] if err[i] else A["cam_C"][i]) for i in np.flatnonzero(present))
    out["top1_camera_pairs"] = [dict(query=a, top=b, queries=k, errors=pairs.get((a, b), 0)) for (a, b), k in allpairs.most_common()]
    out["W_kind_of_errors"] = dict(collections.Counter(R[i]["W_kind"] for i in np.flatnonzero(err)))
    print("saved", common.save_json(out, "attributes.json"))
    per = {k: [None if (isinstance(x, float) and np.isnan(x)) else (bool(x) if isinstance(x, (bool, np.bool_)) else x) for x in A[k]]
           for k in A}
    print("saved", common.save_json(per, "attributes_per_query.json", indent=None))
    for k, v in out["bins"].items():
        if not k.startswith("cam"):
            print(k, [(b["bin"], b["queries"], None if b["error_rate"] is None else round(b["error_rate"], 3)) for b in v])
    print({k: v for k, v in out["distributions"].items()})


if __name__ == "__main__":
    main()
