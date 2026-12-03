"""The sample of Top-1 errors for labelling (README, Section 2.5), the order of the cross-check and the blank sheet. CPU only.

Population: the present queries (a correct sighting in another camera) whose first-ranked sighting under the registered
protocol is not correct (another GT vehicle or no GT label). Sample: a simple random sample of 60 of them without
replacement (all if fewer), numpy default_rng(SEED_SAMPLE).choice over the population in query order; case ids C01 ... in
the order of the draw. Cross-check order: a permutation of the case ids with numpy default_rng(SEED_ORDER), so that the
first n cases are a simple random subset for every n.

  uv run python sample.py --index <final S05 index>
      -> results/sample.json, results/sample.csv, results/crosscheck_order.csv, results/labels_human.csv (blank)
"""
import argparse
import csv
import os

import numpy as np

import common
import labels

N_CASES, SEED_SAMPLE, SEED_ORDER = 60, 20261203, 4711


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="the final S05 index")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sample")
    args = ap.parse_args()
    if os.path.exists(os.path.join(common.OUT, "sample.csv")) and not args.force:
        raise SystemExit("results/sample.csv exists; the sample is drawn once (--force to overwrite)")
    human = os.path.join(common.OUT, "labels_human.csv")
    if os.path.exists(human) and not all(labels.is_blank(r) for r in labels.read_sheet(human)):
        raise SystemExit("results/labels_human.csv holds labels of the cross-check; it is never overwritten")
    D = common.load(args.index)
    pop = common.top1_errors(D)
    pick = pop[np.random.default_rng(SEED_SAMPLE).choice(len(pop), size=min(N_CASES, len(pop)), replace=False)]
    rows = []
    for n, i in enumerate(pick, 1):
        o = common.ranking(D["S"][i], D["qcam"][i], D["cam"])
        pos = np.flatnonzero(D["lab"][o] == D["qgid"][i])
        w, c = o[0], o[pos[0]]
        rows.append(dict(case_id=f"C{n:02d}", query_index=int(i), query=f"{D['qcam'][i]}/{int(D['qgid'][i])}",
                         query_camera=str(D["qcam"][i]), query_vehicle=int(D["qgid"][i]), query_frame=int(D["qframe"][i]),
                         query_box=" ".join(f"{x:g}" for x in D["qbox"][i]),
                         wrong_sighting=str(D["sid"][w]), wrong_label=int(D["lab"][w]), wrong_score=round(float(D["S"][i, w]), 6),
                         correct_sighting=str(D["sid"][c]), correct_rank=int(pos[0]) + 1, correct_score=round(float(D["S"][i, c]), 6),
                         top_at_or_above_demo_threshold=bool(D["S"][i, w] >= common.T_DEMO)))
    order = [rows[k]["case_id"] for k in np.random.default_rng(SEED_ORDER).permutation(len(rows))]
    os.makedirs(common.OUT, exist_ok=True)
    with open(os.path.join(common.OUT, "sample.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(common.OUT, "crosscheck_order.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["position", "case_id"])
        wr.writerows([(k, c) for k, c in enumerate(order, 1)])
    by_id = {r["case_id"]: r for r in rows}
    labels.write_sheet(os.path.join(common.OUT, "labels_human.csv"), [{k: by_id[c][k] for k in labels.ID_COLUMNS} for c in order])
    common.save_json(dict(population=int(len(pop)), cases=len(rows), seed_sample=SEED_SAMPLE, seed_order=SEED_ORDER,
                          population_wrong_labelled=int(sum(D["lab"][common.ranking(D["S"][i], D["qcam"][i], D["cam"])[0]] >= 0 for i in pop)),
                          sample_wrong_labelled=int(sum(r["wrong_label"] >= 0 for r in rows)),
                          population_query_indices=[int(i) for i in pop]), "sample.json")
    print(f"{len(rows)} cases drawn from {len(pop)} Top-1 errors; order: {' '.join(order[:10])} ...")


if __name__ == "__main__":
    main()
