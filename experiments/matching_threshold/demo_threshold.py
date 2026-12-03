"""Found and false-found rates of the frozen method at the threshold of the demo index (0.74) next to the pre-registered
threshold (0.78). CPU only.

The demo index carries 0.74, a decision taken after the S05 evaluation and not part of the pre-registered selection
(results/selection.json still holds 0.78, the outcome of the threshold rule). 0.74 is the value of the same rule on S02
with the query's own camera removed from the gallery first (results/own_camera_removed.json). This script reports fixed
values; it selects nothing.

Decision scores (best score over the other cameras) of present and leave-vehicle-out absent queries, from:
  S02, registered protocol            results/threshold.json
  S02, own camera removed             results/own_camera_removed.json
  S05, registered protocol            results/s05.json
  S05, own camera removed             recomputed with s05_diagnostics.own_camera_job (results/s05_diagnostics.json stores
                                      the rates at 0.78 only)

  uv run python demo_threshold.py --index <S05 index>        # -> results/demo_threshold.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "3"

import argparse  # noqa: E402
import multiprocessing  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import common  # noqa: E402
import s05_diagnostics  # noqa: E402
import threshold  # noqa: E402

DEMO = 0.74


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="S05 index (embeddings, cameras and GT labels are read; its threshold is not used)")
    args = ap.parse_args()
    sel = common.load_json("selection.json")
    m, params, t_reg = sel["matching"]["method"], sel["matching"]["params"], sel["threshold"]["value"]
    T, OC, S5, S5D = (common.load_json(f) for f in ("threshold.json", "own_camera_removed.json", "s05.json", "s05_diagnostics.json"))
    dist = {("S02", "registered"): T["distributions"], ("S02", "own camera removed"): OC["threshold"][m]["distributions"],
            ("S05", "registered"): S5["distributions"]}

    s05_diagnostics.load(args.index)
    D = s05_diagnostics.D
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"), initializer=s05_diagnostics.load, initargs=(args.index,)) as ex:
        res = {}
        for part in ex.map(s05_diagnostics.own_camera_job, [(c, m, params) for c in np.unique(D["qcam"])]):
            res.update(part)
    best = np.array([res[i][4] for i in range(len(D["Q"]))])
    absent = np.array([res[i][6] for i in range(len(D["Q"]))])
    present = ~np.isnan(absent)
    dist[("S05", "own camera removed")] = dict(present=best[present].tolist(), absent=absent[present].tolist())
    z = S5D["own_camera_removed"]["at_frozen_threshold"]  # the recomputation must reproduce the stored rates at 0.78
    assert threshold.rates(best[present], absent[present], t_reg) == (z["found"], z["false_found"])

    rows = []
    for (scen, setting), dd in dist.items():
        p, a = np.array(dd["present"]), np.array(dd["absent"])
        row = dict(scenario=scen, setting=setting, present=int(len(p)), absent=int(len(a)))
        for name, t in (("registered_threshold", t_reg), ("demo_threshold", DEMO)):
            f, ff = threshold.rates(p, a, t)
            row[name] = dict(threshold=t, found=f, false_found=ff, balanced_accuracy=(f + 1 - ff) / 2)
        rows.append(row)
        print(scen, setting, {k: v for k, v in row.items() if k.endswith("threshold")})
    out = dict(method=m, params=params, demo_threshold=DEMO, registered_threshold=t_reg,
               note=("The demo index carries 0.74, a decision taken after the S05 evaluation, not part of the pre-registered "
                     "selection (results/selection.json still holds 0.78). 0.74 is the threshold rule applied on S02 with the own "
                     "camera removed from the gallery first. Fixed values are reported; nothing is selected."),
               rows=rows)
    print("saved", common.save_json(out, "demo_threshold.json"))


if __name__ == "__main__":
    main()
