"""POST-HOC descriptive row: "Range, either direction" (designed after seeing the results; README Section 6).

Not a replacement for the primary None / Range / KDE rows of results/S05_results.json, which this script does not
modify. PR #7's Range rule accepts a candidate when the centre-time difference d = t(gallery) - t(query) lies in
the S04 range of the ordered camera pair (query camera, gallery camera), with a margin, else falls back to the
global gap window. The either-direction rule also accepts d when -d fits that range, i.e. it adds the direction
of travel that S04 never showed for the pair:

  mirror = (window, {pair: (-hi, -lo)})       same margin (hi - lo is unchanged), same fallback window
  ok     = evaluate.range_mask(T, prior) | evaluate.range_mask(T, mirror)

S04 ranges are already mirror-consistent ((b, a) = -(a, b) for every pair), so where S04 saw both directions the
rule changes nothing. Everything else is PR #7's code, imported unchanged: priors, queries, per-query metrics,
the paired query bootstrap and the vehicle-level cluster bootstrap. The vehicle bootstrap draws depend only on the
seed and the number of vehicles, so the intervals here use the same draws as the stored rows.

  cd experiments/travel_time_pipeline
  uv run --project ../travel_time --locked python sym_range.py --estimate            # times only, no embeddings
  uv run --project ../travel_time --locked python sym_range.py --models vs_finetuned vs_siglip2_b_256

Writes results/range_either_direction.json. Before writing, the recomputed None and Range rows must equal the
stored rows of results/S05_results.json (metrics and intervals).
"""
import argparse
import json
import os
import sys

import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(EXP, "..", "travel_time")))
sys.path.insert(0, EXP)
import evaluate as ev  # noqa: E402  (experiments/travel_time/evaluate.py, unchanged)
import tracklets as tt  # noqa: E402
import evaluate_pipeline as ep  # noqa: E402  (this experiment: sets, guards)

COND = "range_either_direction_posthoc"
LABEL = "Range, either direction (post-hoc, descriptive)"
OUT = os.path.join(EXP, "results", "range_either_direction.json")


def masks(T, prior):
    window, ranges = prior
    mirror = (window, {k: (-hi, -lo) for k, (lo, hi) in ranges.items()})
    ok = ev.range_mask(T, prior)
    return ok, ok | ev.range_mask(T, mirror)


def pair_stats(T, qidx, prior, ok, ok_s):
    cam = np.array([t["cam"] for t in T])
    gid = np.array([t["gid"] for t in T])
    Q = np.zeros(len(T), bool)
    Q[qidx] = True
    cand = Q[:, None] & (cam[None, :] != cam[:, None])
    pos = cand & (gid[None, :] == gid[:, None]) & (gid[:, None] >= 0)
    neg = cand & ~pos
    learned = np.zeros_like(cand)
    for (a, b) in prior[1]:
        learned |= (cam[:, None] == a) & (cam[None, :] == b)
    out_pos = pos & ~ok
    all_out = lambda m: sum(1 for i in qidx if not m[i][pos[i]].any())
    return dict(positive_pairs=int(pos.sum()), negative_pairs=int(neg.sum()),
                positives_penalised_range=round(float((~ok)[pos].mean()), 4),
                positives_penalised_either=round(float((~ok_s)[pos].mean()), 4),
                out_of_window_positives=int(out_pos.sum()), recovered=int((out_pos & ok_s).sum()),
                out_of_window_positives_in_fallback_pairs=int((out_pos & ~learned).sum()),
                negatives_penalised_range=round(float((~ok)[neg].mean()), 4),
                negatives_penalised_either=round(float((~ok_s)[neg].mean()), 4),
                queries_all_positives_penalised_range=all_out(ok), queries_all_positives_penalised_either=all_out(ok_s))


def estimate(prior):
    """Times only (the assessment logged on 2026-12-03): uses the exported index.json of each set, no embeddings."""
    window, ranges = prior
    anti = sum(1 for k, (lo, hi) in ranges.items() if (k[1], k[0]) in ranges and np.allclose(ranges[(k[1], k[0])], (-hi, -lo)))
    print(f"S04 ordered pairs {len(ranges)}; mirror-consistent (b,a) = -(a,b): {anti}; ranges containing 0 s: "
          f"{sum(lo <= 0 <= hi for lo, hi in ranges.values())}")
    for name in ep.SETS:
        T = json.load(open(os.path.join(ep.TT_CACHE, name, "index.json")))["tracklets"]
        qidx = ev.queries(T)
        s = pair_stats(T, qidx, prior, *masks(T, prior))
        print(name, json.dumps(s))


def evaluate_model_set(model, name, prior, stored):
    T, index = ev.load_set(name, model)
    ep.check_times(name, index)
    Q = np.stack([t["wmean"] for t in T])
    S0 = Q @ Q.T
    ok, ok_s = masks(T, prior)
    qidx = ev.queries(T)
    pq = {"none": ev.per_query(T, S0, qidx),
          "range": ev.per_query(T, S0 + np.where(ok, 0.0, ev.RANGE_PENALTY), qidx),
          COND: ev.per_query(T, S0 + np.where(ok_s, 0.0, ev.RANGE_PENALTY), qidx)}
    qgid = [T[i]["gid"] for i in qidx]
    r1v, n_veh = ev.vehicle_ci(qgid, pq["none"][0], {c: pq[c][0] for c in ("range", COND)})
    apv, _ = ev.vehicle_ci(qgid, pq["none"][2], {c: pq[c][2] for c in ("range", COND)})
    rows = {}
    for cond in ("none", "range", COND):
        row = dict(model=model, set=name, scope=ep.SETS[name][0], eval_type=ep.SETS[name][1], condition=cond,
                   **ev.summarize(pq[cond]), n_vehicles=n_veh)
        if cond != "none":
            row["dR1"], row["dR1_lo"], row["dR1_hi"] = ev.paired_ci(pq["none"][0], pq[cond][0])
            row["dmAP"], row["dmAP_lo"], row["dmAP_hi"] = ev.paired_ci(pq["none"][2], pq[cond][2])
            row["dR1_vehicle_lo"], row["dR1_vehicle_hi"] = r1v[cond][1:]
            row["dmAP_vehicle_lo"], row["dmAP_vehicle_hi"] = apv[cond][1:]
        rows[cond] = row
    # guard: None and Range must reproduce the stored primary rows exactly
    for cond in ("none", "range"):
        ref = stored[(model, name, cond)]
        diff = {k: (v, ref[k]) for k, v in rows[cond].items() if k in ref and v != ref[k]}
        if diff:
            sys.exit(f"ERROR: {model}/{name}/{cond} differs from results/S05_results.json: {diff}")
    rows[COND]["post_hoc"] = True
    return rows[COND], pair_stats(T, qidx, prior, ok, ok_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--estimate", action="store_true", help="times-only estimate (no embeddings, writes nothing)")
    ap.add_argument("--models", nargs="+", default=["vs_finetuned", "vs_siglip2_b_256"], choices=sorted(ep.MODELS))
    args = ap.parse_args()
    ev.CACHE = ep.TT_CACHE
    ref = json.load(open(ep.PR7))
    train = tt.gt_tracklet_times(ev.TRAIN_SCEN)
    prior, kde = ev.learn_range_prior(train), ev.fit_kde(train)
    if json.loads(json.dumps(ep.priors_block(train, prior, kde))) != ref["priors"]:
        sys.exit("ERROR: S04 prior block differs from PR #7's stored priors")
    if args.estimate:
        return estimate(prior)
    res = json.load(open(os.path.join(ep.OUT, "S05_results.json")))
    stored = {(r["model"], r["set"], r["condition"]): r for r in res["results"]}
    rows, stats = [], {}
    for model in args.models:
        for name in ep.SETS:
            row, stats[name] = evaluate_model_set(model, name, prior, stored)
            rows.append(row)
            print(f"  {model:17} {name:15} either-direction  R1 {row['R1']:.3f}  mAP {row['mAP']:.3f}  "
                  f"dmAP {row['dmAP']:+.4f} veh [{row['dmAP_vehicle_lo']:+.4f}, {row['dmAP_vehicle_hi']:+.4f}]  "
                  f"dR1 {row['dR1']:+.4f} veh [{row['dR1_vehicle_lo']:+.4f}, {row['dR1_vehicle_hi']:+.4f}]")
    result = dict(
        status="POST-HOC, descriptive: designed after seeing the results of results/S05_results.json (README Section 6). "
               "Not a replacement for the primary None / Range / KDE rows, which stay in results/S05_results.json.",
        condition=COND, label=LABEL,
        rule="accept a candidate if PR #7's Range rule accepts it or accepts it with the S04 pair range mirrored "
             "((lo, hi) -> (-hi, -lo)); same margin 10 s + 25 % of the range width, same global-window fallback, "
             f"same penalty {ev.RANGE_PENALTY} outside",
        code="sym_range.py; experiments/travel_time/evaluate.py imported unchanged (range_mask, per_query, paired_ci, vehicle_ci)",
        guards="S04 prior block equals PR #7's; recomputed None and Range rows equal results/S05_results.json exactly",
        bootstrap=ref["config"]["bootstrap"], bootstrap_vehicle=ev.VEHICLE_CI_DOC,
        pair_stats_by_set=stats, results=rows,
        run=dict(git=tt.git_state(), numpy=np.__version__, python=sys.version.split()[0]))
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Wrote {os.path.relpath(OUT, EXP)}")


if __name__ == "__main__":
    main()
