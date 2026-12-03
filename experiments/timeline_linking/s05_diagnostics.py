"""Diagnostics of the S05 application, computed after results/s05.json was written (README, Section 9). They select,
tune and change nothing: the time gaps between the time-consecutive labelled sightings of one GT vehicle (as Section 4
reports them for S02), which show how often the 60 s gate of the selected setting can split a vehicle, and the GT
composition of the largest groups of the stored linking. CPU only.

  uv run python s05_diagnostics.py --index <final S05 index>     # -> results/s05_diagnostics.json
"""
import argparse
import collections
import json
import os

import numpy as np

import common
import evaluate
from vehicle_search.index import load_index

LARGEST = 5  # largest groups described


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="the final S05 index with the stored linking and gt_labels.json")
    args = ap.parse_args()
    r5 = common.load_json("s05.json")
    if r5 is None:
        raise SystemExit("results/s05.json is missing; these diagnostics follow the S05 application")
    idx = load_index(args.index)
    if idx.groups is None or idx.manifest["linking"]["groups"] != r5["linking"]["groups"]:
        raise SystemExit("the index does not hold the linking of results/s05.json")
    labels = json.load(open(os.path.join(args.index, "gt_labels.json")))["labels"]
    lab = np.array([labels[s["sighting_id"]] for s in idx.sightings])
    sizes = np.bincount(idx.groups)
    largest = []
    for g in np.argsort(-sizes, kind="stable")[:LARGEST]:
        m = np.flatnonzero(idx.groups == g)
        cnt = collections.Counter(int(x) for x in lab[m])
        largest.append(dict(group=int(g), sightings=int(len(m)), cameras=len({idx.sightings[r]["camera"] for r in m}),
                            vehicles=len([v for v in cnt if v >= 0]), unlabelled=cnt.get(-1, 0),
                            most_frequent_vehicle_sightings=max((n for v, n in cnt.items() if v >= 0), default=0)))
    out = dict(added_after_s05_result=True, scenario=r5["scenario"], index=os.path.basename(os.path.normpath(args.index)),
               gt_time_gaps=evaluate.gt_time_gaps(idx, lab), largest_groups=largest,
               group_sizes=dict(collections.Counter(int(x) for x in sizes)))
    print("saved", common.save_json(out, "s05_diagnostics.json"))
    print(json.dumps(out["gt_time_gaps"]), json.dumps(largest))


if __name__ == "__main__":
    main()
