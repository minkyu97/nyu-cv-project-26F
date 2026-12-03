"""Check of the S02 index rebuilt with the frozen selection: the scoring of the demo (vehicle_search.search.score with the
manifest's matching, and search_embedding with the manifest's threshold) against the experiment's implementation
(matching.py) and its per-query results (results/per_query.json, full-S02 optimum of the chosen method). CPU only.

  uv run python check_index.py        # -> results/index_check_S02.json
"""
import os

import numpy as np

import common
import evaluate
import matching
from vehicle_search import search
from vehicle_search.index import load_index


def main():
    sel = common.load_json("selection.json")
    m, params, t = sel["matching"]["method"], sel["matching"]["params"], sel["threshold"]["value"]
    path = os.path.join(common.CACHE, "indexes", f"S02_{common.COMBINATION}_{m}")
    idx = load_index(path)
    assert idx.manifest["matching"] == dict(method=m, params=params) and idx.manifest["threshold"] == t
    d = evaluate.load_s02()
    assert np.array_equal(idx.embeddings, d["G"]) and [s["sighting_id"] for s in idx.sightings] == [s["sighting_id"] for s in d["idx"].sightings]
    Q, qcam, qgid, cam, lab = d["Q"], d["qcam"], d["qgid"], d["cam"], d["lab"]
    S = search.score(Q, idx).astype(np.float64)  # the demo's scores, float32
    st = matching.prepare(m, d["G"], cam, params)
    S_exp = np.stack([matching.score(m, Q[i], st) for i in range(len(Q))])
    rows = [evaluate.query_metrics(S[i], qcam[i], qgid[i], d["n_other"][i], cam, lab) for i in range(len(Q))]
    ap = np.array([x[0] for x in rows])
    best = np.array([x[4] for x in rows])
    ref = common.load_json("per_query.json")["methods"][m]["full"]
    ref_ap, ref_best = np.array(ref["ap"]), np.array(ref["best"])
    # one search per query through search_embedding, own camera excluded, manifest threshold
    found_api = []
    for i in range(len(Q)):
        r = search.search_embedding(idx, Q[i], top_k=None, exclude_cameras=[str(qcam[i])])
        found_api.append(r.found)
        assert np.array_equal(np.array([h.score for h in r.hits], np.float32), np.sort(S[i][[h.row for h in r.hits]]).astype(np.float32)[::-1])
    out = dict(index=os.path.basename(path), method=m, params=params, threshold=t,
               score_max_abs_difference_demo_vs_experiment=float(np.abs(S - S_exp).max()),
               per_query_ap_identical=int(sum(round(float(a), 6) == b for a, b in zip(ap, ref_ap))), queries=int(len(Q)),
               per_query_ap_max_abs_difference=float(np.abs(np.round(ap, 6) - ref_ap).max()),
               mAP_demo=float(ap.mean()), mAP_experiment=float(np.mean(ref_ap)),
               found_at_threshold_identical=int(sum((b >= t) == (r >= t) for b, r in zip(best, ref_best))),
               found_api_equals_decision_score=bool(all(f == (b >= t) for f, b in zip(found_api, best))))
    print(out)
    print("saved", common.save_json(out, "index_check_S02.json"))


if __name__ == "__main__":
    main()
