"""Camera-pair travel-time Range prior, the table of the time gate `range` of link.py. The prior and its settings are
those of `experiments/travel_time` (learn_range_prior, time_ok, range_mask): learned from the GT of one scenario and
applied, by camera id, to the scenarios that share its cameras (CityFlowV2 camera ids name one physical camera in every
scenario).

  learn(root, scenario, apply_to=())    the table (a JSON-serialisable dict)
  tables(directory=None)                [(path, table)] of the stored Range tables (default directory: TABLES, priors/)
  table_for(scenario, directory=None)   (path, table) of the stored table that applies to a scenario, or None
  coverage(table, cameras)              ordered camera pairs among `cameras` that have a learned range

Learning, from the GT tracklets (one per camera and GT id, from its first to its last annotated frame, in synchronized
time: offset of the camera + (frame - 1) / fps):
  ranges   for every ordered camera pair (A, B) with A != B, the minimum and maximum of centre(B) - centre(A) over the
           pairs of GT tracklets of one vehicle in A and in B
  window   the 99th percentile of the gaps between the GT tracklets of one vehicle in two cameras (0 when they overlap),
           over all such ordered pairs
The gate (link.RangeGate) allows a pair of sightings in cameras A and B when centre(B) - centre(A) lies in
[lo - m, hi + m] with m = margin_seconds + margin_fraction * (hi - lo), and a pair of cameras without a learned range
(also two sightings of one camera) when the gap between the two sightings is at most the window.

  uv run python -m vehicle_search.range_prior --scenario S04 --apply-to S05 --out priors/range_s04.json
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np

from . import config, dataset

TABLES = os.path.join(config.PROJECT, "priors")  # the stored tables, searched by table_for()
MARGIN_SECONDS, MARGIN_FRACTION = 10.0, 0.25    # widening of a learned range (experiments/travel_time)
WINDOW_PERCENTILE = 99                          # global window of the pairs without a learned range


def gt_tracklets(root, scen):
    """One record per (camera, GT id): camera, gid and the synchronized time of its first and last annotated frame."""
    offsets = dataset.time_offsets(root, scen)
    out = []
    for cam in dataset.cameras(root, scen):
        fps = dataset.video_info(root, scen, cam)["fps"]
        g = dataset.load_gt(root, scen, cam)
        for gid in np.unique(g[:, 1]):
            f = g[g[:, 1] == gid, 0]
            out.append(dict(camera=cam, gid=int(gid), t0=float(dataset.sync_time(f.min(), fps, offsets[cam])),
                            t1=float(dataset.sync_time(f.max(), fps, offsets[cam]))))
    return out


def learn(root, scen, apply_to=()):
    """The Range prior of scenario `scen` from its GT -> table (see the module docstring); apply_to: the scenarios the
    table is meant for (same cameras, other footage), recorded in the table and used by table_for()."""
    trk = gt_tracklets(root, scen)
    gaps, pair = [], collections.defaultdict(list)
    for a in trk:  # every ordered pair, as experiments/travel_time does (the percentile depends on it)
        for b in trk:
            if a["gid"] == b["gid"] and a["camera"] != b["camera"]:
                gaps.append(max(0.0, b["t0"] - a["t1"], a["t0"] - b["t1"]))
                pair[(a["camera"], b["camera"])].append((b["t0"] + b["t1"]) / 2 - (a["t0"] + a["t1"]) / 2)
    if not gaps:
        raise ValueError(f"the GT of {scen} holds no vehicle seen by two cameras")
    ranges = collections.defaultdict(dict)
    for (a, b), v in sorted(pair.items()):
        ranges[a][b] = [min(v), max(v)]
    examples = collections.Counter(len(v) for v in pair.values())
    return dict(prior="range", source="experiments/travel_time", learned_from=scen, apply_to=sorted(set(apply_to)),
                window_seconds=float(np.percentile(gaps, WINDOW_PERCENTILE)), margin_seconds=MARGIN_SECONDS,
                margin_fraction=MARGIN_FRACTION,
                counts=dict(vehicles=len({t["gid"] for t in trk}), tracklets=len(trk), same_vehicle_pairs=len(gaps),
                            camera_pairs=len(pair), camera_pairs_with_one_example=examples.get(1, 0)),
                ranges=dict(ranges))


def coverage(table, cameras):
    """-> (number of ordered pairs of distinct cameras with a learned range, number of all such pairs, the pairs without)."""
    cams = sorted(set(cameras))
    pairs = [(a, b) for a in cams for b in cams if a != b]
    without = [p for p in pairs if p[1] not in table["ranges"].get(p[0], {})]
    return len(pairs) - len(without), len(pairs), without


def dumps(table):
    """JSON text of a table, one line per [lo, hi] range."""
    return re.sub(r"\[\s+([^\[\]{}]+?)\s+\]", lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]",
                  json.dumps(table, indent=1)) + "\n"


def load_table(path):
    with open(path) as f:
        table = json.load(f)
    if not isinstance(table, dict) or table.get("prior") != "range":
        raise ValueError(f"{path} is not a Range prior table")
    return table


def tables(directory=None):
    """[(path, table)] of the Range prior tables in `directory` (default TABLES), by file name; a JSON file whose `prior`
    is not "range" is skipped."""
    out = []
    for p in sorted(glob.glob(os.path.join(directory or TABLES, "*.json"))):
        with open(p) as f:
            table = json.load(f)
        if isinstance(table, dict) and table.get("prior") == "range":
            out.append((p, table))
    return out


def table_for(scen, directory=None):
    """(path, table) of the table in `directory` (default TABLES) whose apply_to holds `scen`; None if there is none.
    ValueError if several apply."""
    found = [(p, t) for p, t in tables(directory) if scen in t.get("apply_to", [])]
    if len(found) > 1:
        raise ValueError(f"several Range prior tables apply to {scen}: {', '.join(os.path.basename(p) for p, _ in found)}")
    return found[0] if found else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--scenario", required=True, help="scenario whose GT the prior is learned from (e.g. S04)")
    ap.add_argument("--apply-to", nargs="*", default=[], help="scenarios the table is meant for (e.g. S05)")
    ap.add_argument("--dataset", default=None, help="CityFlowV2 root (default: the repository's dataset/)")
    ap.add_argument("--out", default=None, help="table file (default priors/range_<scenario>.json)")
    args = ap.parse_args(argv)
    root = args.dataset or config.project_path(config.DEFAULTS["paths"]["dataset"])
    table = learn(root, args.scenario, args.apply_to)
    out = args.out or os.path.join(TABLES, f"range_{args.scenario.lower()}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write(dumps(table))
    os.replace(tmp, out)
    cov = {}
    for s in table["apply_to"]:
        n, total, without = coverage(table, dataset.cameras(root, s))
        common = set.intersection(*(set(p) for p in without)) if without else set()
        cov[s] = dict(pairs_with_range=n, pairs=total, pairs_without_range=len(without),
                      cameras_in_every_pair_without_range=sorted(common))
    print(json.dumps(dict(table=os.path.abspath(out), window_seconds=table["window_seconds"], counts=table["counts"],
                          coverage=cov), indent=1))


if __name__ == "__main__":
    main()
