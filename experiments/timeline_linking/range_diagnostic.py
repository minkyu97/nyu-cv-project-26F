"""Post-hoc diagnostic on S05, added after the S05 application (README, Section 9.1). It selects, tunes and changes
nothing: the demo keeps the stored linking by default. It re-links the final S05 index in memory with the camera-pair
travel-time prior of experiments/travel_time (the time gate `range` of vehicle_search.link, table
vehicle_search/priors/range_s04.json, learned from the S04 GT) in place of the stored gate (max_gap 60 s), with the same
method, threshold and group score, and evaluates it as apply_final.py evaluates the stored linking (same queries,
threshold of the index manifest, bootstrap over the S05 vehicles). Five linkings:
  stored                          the linking stored in the index (average linkage at 0.70, max_gap 60 s, group score max)
  range                           the same with the Range gate (the rule of experiments/travel_time: pairs without a
                                  learned range and two sightings of one camera use the table's window, 148.8 s)
  range_undirected                the same with the Range gate applied in either direction of travel (directed=False)
  range_stored_window             the Range gate with the window of the stored gate (60 s) in place of the table's, so
                                  that only the camera-pair ranges differ from the stored linking
  range_stored_window_undirected  the same in either direction of travel
The index is only read. CPU only.

  uv run python range_diagnostic.py --index <final S05 index>     # -> results/s05_range_diagnostic.json
"""
import argparse
import collections
import dataclasses
import json
import os
import time

import numpy as np

import apply_final
import common
import evaluate
from vehicle_search import config, link, range_prior, search, suggest
from vehicle_search.index import load_index

COMPARED = ("first_f1", "first_p", "first_r", "first_maj", "best_f1")


def suggestion_values(idx, S, qcam, qgid, ncor, t, group_score):
    """Per-query values of the suggestions of one linking (as apply_final.py)."""
    vals = collections.defaultdict(list)
    for q in range(len(S)):
        res = suggest.suggest(idx, S[q], top_k=common.TOP_K, threshold=t, exclude_cameras=[qcam[q]], group_score=group_score)
        first, best, off = evaluate.first_and_best([s.rows for s in res.suggestions], qgid[q], ncor[q])
        for k in evaluate.FIELDS:
            vals[f"first_{k}"].append(first[k])
            vals[f"best_{k}"].append(best[k])
        vals["offered"].append(off)
    return {k: np.array(v) for k, v in vals.items()}


def gate_pairs(gate, idx, lab, cam):
    """Share of the pairs of sightings in two different cameras that the gate allows: all pairs, and the pairs of two
    labelled sightings of one GT vehicle."""
    ok = np.asarray(gate.allowed(idx.sightings), bool)
    iu = np.triu_indices(len(idx), 1)
    cross = cam[iu[0]] != cam[iu[1]]
    same = cross & (lab[iu[0]] >= 0) & (lab[iu[0]] == lab[iu[1]])
    return dict(cross_camera_pairs=int(cross.sum()), cross_camera_allowed=float(ok[iu][cross].mean()),
                same_vehicle_pairs=int(same.sum()), same_vehicle_allowed=float(ok[iu][same].mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="the final S05 index with the stored linking and gt_labels.json")
    ap.add_argument("--dataset", default=None, help="CityFlowV2 root (default: the repository's dataset/)")
    args = ap.parse_args()
    r5 = common.load_json("s05.json")
    if r5 is None:
        raise SystemExit("results/s05.json is missing; this diagnostic follows the S05 application")
    idx = load_index(args.index)
    entry = idx.manifest.get("linking")
    if idx.groups is None or entry != r5["linking"]:
        raise SystemExit("the index does not hold the linking of results/s05.json")
    scen = idx.manifest["scenarios"][0]
    found = range_prior.table_for(scen)
    if found is None:
        raise SystemExit(f"no Range prior table applies to {scen}")
    path, table = found
    root = args.dataset or config.project_path(config.DEFAULTS["paths"]["dataset"])
    Z = dict(np.load(os.path.join(common.CACHE, "queries", f"{scen}.npz")))
    apply_final.check_queries(Z, idx, root)
    Q, qcam, qgid = Z["q_emb"], [str(c) for c in Z["q_cam"]], Z["q_gid"].astype(int)
    labels = json.load(open(os.path.join(args.index, "gt_labels.json")))["labels"]
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    cam = np.array([s["camera"] for s in idx.sightings])
    t = idx.manifest["threshold"]
    S = search.score(Q, idx)
    ncor = np.array([int(((cam != qcam[q]) & (lab == qgid[q])).sum()) for q in range(len(Q))])
    prim = ncor > 0
    W = common.bootstrap_weights(np.unique(qgid), qgid[prim])
    evaluate.D.update(idx=idx, lab=lab, cam=cam, S=S, qcam=qcam, qgid=qgid, ncor=ncor, threshold=t)

    method, thr, k, gs = entry["method"], entry["params"]["threshold"], entry["params"].get("k"), entry["group_score"]
    stored = link.make_gate(entry["gate"])
    if stored.name != "max_gap":
        raise SystemExit(f"the stored linking has the gate {stored.name}, not max_gap")
    narrow = dict(table, window_seconds=stored.seconds)  # the fallback window of the stored gate
    gates = dict(stored=stored, range=link.RangeGate(table), range_undirected=link.RangeGate(table, directed=False),
                 range_stored_window=link.RangeGate(narrow), range_stored_window_undirected=link.RangeGate(narrow, directed=False))
    out, vals = {}, {}
    for name, gate in gates.items():
        t0 = time.perf_counter()
        g = link.link(idx, method, thr, k, gate)
        secs = time.perf_counter() - t0
        if name == "stored" and not np.array_equal(g, idx.groups):
            raise SystemExit("re-linking with the stored settings does not reproduce the stored groups")
        vals[name] = suggestion_values(dataclasses.replace(idx, groups=g), S, qcam, qgid, ncor, t, gs)
        out[name] = dict(gate=entry["gate"] if name == "stored" else dict(
                             name=gate.name, directed=gate.directed, window_seconds=gate.table["window_seconds"]),
                         link_seconds=round(secs, 2), gate_pairs=gate_pairs(gate, idx, lab, cam),
                         linking_quality=evaluate.linking_quality(g), suggestions=evaluate.summary(vals[name], prim, W))
    if out["stored"]["suggestions"]["primary"] != r5["selected"]["primary"] or out["stored"]["linking_quality"] != r5["linking_quality"]:
        raise SystemExit("the stored linking does not reproduce results/s05.json")
    for name in gates:
        if name == "stored":
            continue
        out[name]["minus_stored"] = {c: evaluate.diff(vals[name][c][prim], vals["stored"][c][prim], W) for c in COMPARED}
    n, total, without = range_prior.coverage(table, cam)
    res = dict(added_after_s05_result=True, changes_no_selection=True, scenario=scen,
               index=os.path.basename(os.path.normpath(args.index)), method=method, threshold=thr, k=k, group_score=gs,
               evaluation_threshold=t, queries=int(len(Q)), queries_with_correct=int(prim.sum()),
               prior=dict(table=os.path.relpath(path, config.PROJECT), learned_from=table["learned_from"],
                          window_seconds=table["window_seconds"], margin_seconds=table["margin_seconds"],
                          margin_fraction=table["margin_fraction"], camera_pairs_with_range=n, camera_pairs=total,
                          camera_pairs_without_range=[f"{a}->{b}" for a, b in without]),
               linkings=out)
    print("saved", common.save_json(res, "s05_range_diagnostic.json"))
    for name, r in out.items():
        q, s = r["linking_quality"], r["suggestions"]
        print(f"{name:31s} groups {q['groups']:4d}  B-cubed F1 {q['bcubed_f1']:.4f}  pairwise F1 {q['pairwise_f1']:.4f}  "
              f"first F1 {s['primary']:.4f} {np.round(s['primary_ci'], 3).tolist()}  link {r['link_seconds']} s"
              + (f"  minus stored {r['minus_stored']['first_f1']['diff']:+.4f} {np.round(r['minus_stored']['first_f1']['ci'], 3).tolist()}"
                 if "minus_stored" in r else ""))


if __name__ == "__main__":
    main()
