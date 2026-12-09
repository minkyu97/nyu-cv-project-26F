"""Travel-time priors (PR #7 protocol) on the exported pipeline inputs (cache/tt/), with the λ policy of README Section 2.

Runs in the locked environment of experiments/travel_time and calls the functions of its evaluate.py / tracklets.py
unchanged (imported, not copied): priors, queries, per-query metrics, paired and vehicle-level bootstrap, λ tuning,
diagnostics. Nothing is written into experiments/travel_time.

  KDE λ   (a) primary: tuned on S04 GT with the model's own embeddings (evaluate.tune_lambda)
          (b) sensitivity: λ = 0.01 of PR #7 (row condition 'kde_lambda_pr7')
          (c) descriptive: the S05 sweep over the λ grid (never used for selection)
  Range   has no λ.

  cd experiments/travel_time_pipeline
  uv run --project ../travel_time --locked python evaluate_pipeline.py --self-test
  uv run --project ../travel_time --locked python evaluate_pipeline.py --models vs_siglip2_b_256
  uv run --project ../travel_time --locked python evaluate_pipeline.py --compare
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
TRAVEL_TIME = os.path.normpath(os.path.join(EXP, "..", "travel_time"))
sys.path.insert(0, TRAVEL_TIME)
import evaluate as ev  # noqa: E402  (experiments/travel_time/evaluate.py, unchanged)
import tracklets as tt  # noqa: E402

sys.path.insert(0, EXP)
import common  # noqa: E402  (this experiment's definitions: run labels of the fine-tuned checkpoints)

TT_CACHE = os.path.join(EXP, "cache", "tt")
OUT = os.path.join(EXP, "results")
PR7 = os.path.join(TRAVEL_TIME, "results", "S05_results.json")
MODELS = {"vs_siglip2_b_256": "bridge: public google/siglip2-base-patch16-256 via vehicle_search.embedders (fp16, batch 64)"}
MODELS |= {common.tt_model(c["label"]): f"fine-tuned SigLIP2-B/16-384, checkpoint SHA-256 {sha} ({c['source']}); via "
                                         "vehicle_search.embedders (fp16, batch 64)"
           for sha, c in common.FINETUNED_CHECKPOINTS.items()}
SETS = {"S05_gt_f1000": ("small", "gt"), "S05_gt": ("full", "gt"), "S05_pipe_f1000": ("small", "predicted"),
        "S05_pipe": ("full", "predicted")}
CONDS = ["none", "range", "kde", "kde_lambda_pr7"]


def priors_block(train, prior, kde):
    """The 'priors' block exactly as evaluate.main() builds it (compared with PR #7's stored block)."""
    return dict(range=dict(global_window_s=round(prior[0], 2), camera_pairs=len(prior[1]),
                           camera_pairs_by_examples=dict(sorted(collections.Counter(
                               min(n, 5) for n in collections.Counter(
                                   (a["cam"], b["cam"]) for a in train for b in train
                                   if a["gid"] == b["gid"] and a["cam"] != b["cam"]).values()).items())),
                           note="key 5 = five or more examples; a pair with one example gets a range of "
                                "width 0, i.e. only the +/- 10 s margin"),
                kde=dict(camera_pairs=len(kde[0]), mean_gap_s=round(kde[1], 2)),
                training_tracklets=len(train), training_vehicles=len({t["gid"] for t in train}),
                time_only_transfer_to_S05=ev.time_only_transfer(prior))


def check_times(name, index):
    """The exported t0/t1 must equal travel_time's synchronized time of the first/last frame."""
    dev = max(max(abs(t["t0"] - float(tt.global_time(index["scen"], t["cam"], t["first"]))),
                  abs(t["t1"] - float(tt.global_time(index["scen"], t["cam"], t["last"])))) for t in index["tracklets"])
    if dev > 1e-6:
        sys.exit(f"ERROR: {name}: exported times differ from travel_time's global_time by {dev}")
    return dev


def evaluate_set(model, name, lam_a, lam_b, prior, kde, train):
    T, index = ev.load_set(name, model)
    tdev = check_times(name, index)
    Q = np.stack([t["wmean"] for t in T])
    S0 = Q @ Q.T
    ok, LP = ev.range_mask(T, prior), ev.log_prior_matrix(T, kde)
    qidx = ev.queries(T)
    pq = {"none": ev.per_query(T, S0, qidx), "range": ev.per_query(T, S0 + np.where(ok, 0.0, ev.RANGE_PENALTY), qidx),
          "kde": ev.per_query(T, S0 + lam_a * LP, qidx), "kde_lambda_pr7": ev.per_query(T, S0 + lam_b * LP, qidx)}
    scope, etype = SETS[name]
    qgid = [T[i]["gid"] for i in qidx]
    r1v, n_veh = ev.vehicle_ci(qgid, pq["none"][0], {c: pq[c][0] for c in CONDS[1:]})
    apv, _ = ev.vehicle_ci(qgid, pq["none"][2], {c: pq[c][2] for c in CONDS[1:]})
    rows = []
    for cond in CONDS:
        m = ev.summarize(pq[cond])
        row = dict(model=model, set=name, scope=scope, eval_type=etype, condition=cond, **m, n_vehicles=n_veh,
                   kde_lambda={"kde": lam_a, "kde_lambda_pr7": lam_b}.get(cond),
                   lambda_policy={"kde": "(a) tuned on S04", "kde_lambda_pr7": "(b) PR #7 value, sensitivity"}.get(cond),
                   ci_unit=ev.CI_UNIT if cond != "none" else None)
        if cond != "none":
            row["dR1"], row["dR1_lo"], row["dR1_hi"] = ev.paired_ci(pq["none"][0], pq[cond][0])
            row["dmAP"], row["dmAP_lo"], row["dmAP_hi"] = ev.paired_ci(pq["none"][2], pq[cond][2])
            row["dR1_vehicle_lo"], row["dR1_vehicle_hi"] = r1v[cond][1:]
            row["dmAP_vehicle_lo"], row["dmAP_vehicle_hi"] = apv[cond][1:]
        rows.append(row)
        print(f"  {model:17} {name:15} {cond:15} R1 {m['R1']:.3f}  R5 {m['R5']:.3f}  mAP {m['mAP']:.3f}  (n={m['n_queries']})"
              + (f"  dmAP {row['dmAP']:+.4f} veh [{row['dmAP_vehicle_lo']:+.4f}, {row['dmAP_vehicle_hi']:+.4f}]" if cond != "none" else ""))
    sweep = {str(lam): ev.summarize(ev.per_query(T, S0 + lam * LP, qidx)) for lam in ev.LAMBDA_GRID}
    info = dict(scope=scope, eval_type=etype, scen=index["scen"], source=index["source"], cams=index["cams"],
                max_frame=index["max_frame"], tracklets=len(T), labelled_tracklets=sum(t["gid"] >= 0 for t in T),
                cameras_used=sorted({t["cam"] for t in T}), queries=len(qidx), vehicles=n_veh,
                crops=sum(len(t["crops"]) for t in index["tracklets"]), selection=index.get("selection"),
                crop_settings=index.get("crop_settings"), predicted_filter=index.get("predicted_filter"),
                source_info=index.get("source_info"), max_time_dev_s=tdev,
                prior_diagnostics=ev.prior_diagnostics(T, qidx, S0, ok, LP, lam_a, prior, kde),
                prior_transfer_breakdown=ev.transfer_breakdown(T, qidx, prior, train),
                prior_transfer_by_camera_pair=ev.transfer_table(T, qidx, prior, train))
    return rows, info, sweep


def write_csv(rows, path):
    fields = ["model", "set", "scope", "eval_type", "condition", "n_queries", "n_vehicles", "R1", "R5", "mAP", "kde_lambda",
              "lambda_policy", "ci_unit", "dR1", "dR1_lo", "dR1_hi", "dmAP", "dmAP_lo", "dmAP_hi",
              "dR1_vehicle_lo", "dR1_vehicle_hi", "dmAP_vehicle_lo", "dmAP_vehicle_hi"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {os.path.relpath(path, EXP)}")


def run(args):
    ev.CACHE = TT_CACHE  # evaluate.load_set / tune_lambda read <CACHE>/<set>/<model>.npy
    ref = json.load(open(PR7))
    norm = lambda x: json.loads(json.dumps(x))
    train = tt.gt_tracklet_times(ev.TRAIN_SCEN)
    prior, kde = ev.learn_range_prior(train), ev.fit_kde(train)
    time_report = tt.check_time(("S04", "S05"))
    if time_report["problems"]:
        sys.exit(f"ERROR: time-base check failed: {time_report['problems']}")
    if norm(time_report) != ref["time_check"]:
        sys.exit("ERROR: time check differs from PR #7's stored time_check")
    pb = priors_block(train, prior, kde)
    if norm(pb) != ref["priors"]:
        sys.exit("ERROR: S04 prior block differs from PR #7's stored priors")
    lam_b = ref["lambda_tuning"]["siglip2_b"]["lambda_best"]
    out_path = os.path.join(OUT, "S05_results.json")
    old = json.load(open(out_path)) if os.path.exists(out_path) else None
    rows, sets_info, lam_info, emb_info, sweeps = [], {}, {}, {}, {}
    for model in args.models:
        if not os.path.exists(os.path.join(TT_CACHE, "S04_gt", f"{model}.npy")):
            sys.exit(f"ERROR: {model}: S04_gt embeddings missing (needed for λ (a))")
        lam_a, lam_info[model] = ev.tune_lambda(model, train)
        print(f"{model}: λ (a) tuned on S04 = {lam_a} (mAP {lam_info[model]['mAP_by_lambda']}); λ (b) PR #7 = {lam_b}")
        emb_info[f"S04_gt/{model}"] = json.load(open(os.path.join(TT_CACHE, "S04_gt", f"{model}.json")))
        for name in args.sets:
            if not os.path.exists(os.path.join(TT_CACHE, name, f"{model}.npy")):
                sys.exit(f"ERROR: {model}/{name}: exported embeddings missing")
            r, info, sw = evaluate_set(model, name, lam_a, lam_b, prior, kde, train)
            rows += r
            sets_info[f"{name}/{model}"] = info
            sweeps[f"{name}/{model}"] = sw
            emb_info[f"{name}/{model}"] = json.load(open(os.path.join(TT_CACHE, name, f"{model}.json")))
    if old:
        clash = sorted({(r["model"], r["set"]) for r in rows} & {(r["model"], r["set"]) for r in old["results"]})
        if clash and not args.overwrite:
            sys.exit(f"ERROR: {out_path} already has results for {clash}; pass --overwrite to replace them")
        new_keys = {(r["model"], r["set"]) for r in rows}
        rows = [r for r in old["results"] if (r["model"], r["set"]) not in new_keys] + rows
        for blk, new in (("sets", sets_info), ("lambda_sweep_S05_descriptive", sweeps), ("embeddings", emb_info)):
            for k, v in old.get(blk, {}).items():
                new.setdefault(k, v)
        for m, v in old.get("lambda_tuning", {}).items():
            lam_info.setdefault(m, v)
    order = {n: i for i, n in enumerate(SETS)}
    rows.sort(key=lambda r: (r["model"], order[r["set"]], CONDS.index(r["condition"])))
    result = dict(
        scenario="S05", prior_training_scenario="S04",
        description="PR #7 travel-time prior comparison re-run on the inputs of main's final pipeline (YOLO26x + NMS 0.40 + "
                    "BoT-SORT + vehicle_search filter; 30 candidates at 512 px, 10 largest, area-weighted). Evaluation code: "
                    "experiments/travel_time/evaluate.py, imported unchanged.",
        config=dict(
            conditions=ref["config"]["conditions"] | {"kde_lambda_pr7": "as kde, with lambda = 0.01 of PR #7 (sensitivity, policy (b))"},
            lambda_policy={"a": "primary: lambda tuned on S04 GT with the model's own embeddings (evaluate.tune_lambda); for "
                                "the fine-tuned models (vs_finetuned, vs_ft_*) the embedder was trained on S01/S03/S04, so their S04 "
                                "scores are optimistic",
                           "b": f"sensitivity: lambda = {lam_b} (PR #7, public SigLIP2-B/256)",
                           "c": "descriptive: S05 sweep over the lambda grid; not used to select anything",
                           "range": "the Range prior has no lambda"},
            lambda_grid=list(ev.LAMBDA_GRID), range_semantics=ref["config"]["range_semantics"],
            camera_mapping=ref["config"]["camera_mapping"], travel_time=ref["config"]["travel_time"],
            bootstrap=ref["config"]["bootstrap"], bootstrap_vehicle=ev.VEHICLE_CI_DOC,
            retrieval="track -> track, other-camera gallery; tracklet embedding = area-weighted mean of the 10 largest of "
                      "up to 30 evenly spaced candidate crops (5 % margin, longest side 512 px)",
            scope={"small": "6 cameras (c010/c016/c020/c025/c029/c033) x frames 1-1000", "full": "all 19 S05 cameras, all frames"},
            models={m: MODELS[m] for m in sorted({r["model"] for r in rows})}),
        time_check=time_report, priors=pb, priors_equal_pr7=True, lambda_tuning=lam_info,
        lambda_sweep_S05_descriptive=sweeps, embeddings=emb_info, sets=sets_info, results=rows,
        run=dict(git=tt.git_state(), travel_time_code="experiments/travel_time/evaluate.py, tracklets.py (imported unchanged)",
                 numpy=np.__version__, python=sys.version.split()[0]))
    os.makedirs(OUT, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Wrote {os.path.relpath(out_path, EXP)}")
    write_csv(rows, os.path.join(OUT, "time_prior_comparison.csv"))


def compare(args):
    """PR #7 -> bridge -> fine-tuned, per set and condition (descriptive: different inputs, no paired intervals)."""
    pr7 = json.load(open(PR7))["results"]
    new = json.load(open(os.path.join(OUT, "S05_results.json")))["results"]
    key = lambda r: (r["set"], r["condition"])
    lines, table = ["| Set | Condition | Run | n | Rank-1 | Recall@5 | mAP | ΔmAP vs None [vehicle CI] |", "|" + " --- |" * 8], []
    runs = [("PR #7 (public SigLIP2-B/256, PR #7 crops)", [r for r in pr7 if r["model"] == "siglip2_b"])]
    for m in MODELS:
        rr = [r for r in new if r["model"] == m]
        if rr:
            runs.append((m, rr))
    for name in SETS:
        for cond in CONDS:
            for label, rr in runs:
                r = next((x for x in rr if key(x) == (name, cond)), None)
                if r is None:
                    continue
                d = (f"{r['dmAP']:+.3f} [{r['dmAP_vehicle_lo']:+.3f}, {r['dmAP_vehicle_hi']:+.3f}]"
                     if cond != "none" and "dmAP_vehicle_lo" in r else "–")
                lines.append(f"| {name} | {cond}{' λ=' + str(r['kde_lambda']) if r.get('kde_lambda') is not None else ''} | {label} | "
                             f"{r['n_queries']} | {r['R1']:.3f} | {r['R5']:.3f} | {r['mAP']:.3f} | {d} |")
                table.append(dict(set=name, condition=cond, run=label, **{k: r.get(k) for k in (
                    "n_queries", "n_vehicles", "R1", "R5", "mAP", "kde_lambda", "dmAP", "dmAP_vehicle_lo", "dmAP_vehicle_hi",
                    "dR1", "dR1_vehicle_lo", "dR1_vehicle_hi")}))
    path = os.path.join(OUT, "comparison_pr7.json")
    with open(path, "w") as f:
        json.dump(dict(note="descriptive: the runs differ in their inputs, so no paired interval between runs is computed",
                       rows=table), f, indent=2)
        f.write("\n")
    print("\n".join(lines))
    print(f"Wrote {os.path.relpath(path, EXP)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--models", nargs="+", default=["vs_siglip2_b_256"], choices=sorted(MODELS))
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--overwrite", action="store_true", help="replace stored results of the same model x set")
    ap.add_argument("--self-test", action="store_true", help="evaluate.self_test(): vectorised priors == scalar reference")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        ev.self_test()
    elif args.compare:
        compare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
