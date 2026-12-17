"""Agreement between the sample labels (results/labels_agent.csv) and the labels of the cross-check by a person
(results/labels_human.csv), on the cases the person labelled (README, Section 6). CPU only.

A case counts as labelled by the person when all fields of the sheet are filled; a case with no field filled is skipped;
a case with some but not all fields filled stops the script. Case ids and identification columns must match those of the
sample labels, and each case may appear once. The derived fields (same side, primary cause) are recomputed from the fields
for both sheets with labels.py. Per field: percent agreement and Cohen's kappa, with 95 % percentile intervals from a
bootstrap over the labelled cases (numpy default_rng(SEED), BOOT resamples); the confusion table of the primary cause.
Kappa is undefined when the expected agreement is 1 (both sheets use one and the same value); such resamples are left out
of its interval and counted. Works for any number n >= 1 of labelled cases (with n = 1 the intervals are degenerate).

  uv run python agreement.py [--human results/labels_human.csv] [--agent results/labels_agent.csv]
      -> results/agreement.json and the tables (Markdown) on standard output
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

import common
import labels

SEED, BOOT = 0, 1000
COMPARED = labels.FIELD_NAMES + labels.DERIVED


def kappa(a, b):
    """Cohen's kappa of two label sequences (None when the expected agreement is 1)."""
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    cats = np.union1d(a, b)
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return None if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)


def load(agent_path, human_path):
    agent = {r["case_id"]: r for r in labels.read_sheet(agent_path)}
    seen, rows, partial = set(), [], []
    for r in labels.read_sheet(human_path):
        c = r["case_id"]
        if c not in agent:
            raise SystemExit(f"case id {c!r} of {human_path} is not in {agent_path}")
        if c in seen:
            raise SystemExit(f"case id {c} appears twice in {human_path}")
        seen.add(c)
        diff = [k for k in labels.ID_COLUMNS if r[k] != agent[c][k]]
        if diff:
            raise SystemExit(f"case {c}: identification columns differ between the sheets: {diff}")
        if labels.is_blank(r):
            continue
        if any(not (r[f] or "").strip() for f in labels.FIELD_NAMES):
            partial.append(c)
            continue
        try:
            rows.append((labels.complete(agent[c]), labels.complete(r)))
        except ValueError as e:
            raise SystemExit(str(e))
    if partial:
        raise SystemExit(f"cases with some but not all fields filled: {', '.join(partial)}")
    if not rows:
        raise SystemExit(f"no case of {human_path} is labelled")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--agent", default=os.path.join(common.OUT, "labels_agent.csv"))
    ap.add_argument("--human", default=os.path.join(common.OUT, "labels_human.csv"))
    ap.add_argument("--out", default=os.path.join(common.OUT, "agreement.json"))
    args = ap.parse_args()
    rows = load(args.agent, args.human)
    n = len(rows)
    ids = [a["case_id"] for a, _ in rows]
    order = [r["case_id"] for r in csv.DictReader(open(os.path.join(common.OUT, "crosscheck_order.csv")))]
    prefix = sorted(ids, key=order.index) == order[:n]
    idx = np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))
    out = dict(cases=n, case_ids=ids, first_n_of_crosscheck_order=prefix, bootstrap=dict(seed=SEED, resamples=BOOT), fields={})
    for f in COMPARED:
        a = np.array([x[f] for x, _ in rows])
        h = np.array([y[f] for _, y in rows])
        agree = float(np.mean(a == h))
        k = kappa(a, h)
        ab = [float(np.mean(a[i] == h[i])) for i in idx]
        kb = [kappa(a[i], h[i]) for i in idx]
        kd = [x for x in kb if x is not None]
        out["fields"][f] = dict(agreement=agree, agreement_ci=[float(x) for x in np.percentile(ab, [2.5, 97.5])],
                                kappa=k, kappa_ci=[float(x) for x in np.percentile(kd, [2.5, 97.5])] if kd else None,
                                kappa_undefined_resamples=len(kb) - len(kd))
    names = labels.CAUSE_NAMES
    conf = {a: {h: sum(x["primary_cause"] == a and y["primary_cause"] == h for x, y in rows) for h in names} for a in names}
    out["primary_cause_confusion"] = conf
    path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    # tables
    print(f"{n} case{'' if n == 1 else 's'} labelled by the person" + ("" if prefix else " (not the first n of the cross-check order)"))
    print("\n| Field | Agreement | 95 % interval | Cohen's kappa | 95 % interval |\n|---|---:|---|---:|---|")
    for f, v in out["fields"].items():
        k = "undefined" if v["kappa"] is None else f"{v['kappa']:.2f}"
        kci = "—" if v["kappa_ci"] is None else f"{v['kappa_ci'][0]:.2f} to {v['kappa_ci'][1]:.2f}"
        print(f"| {f} | {100 * v['agreement']:.0f} % | {100 * v['agreement_ci'][0]:.0f}–{100 * v['agreement_ci'][1]:.0f} % | {k} | {kci} |")
    print("\n| Sample label \\ person | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
    for a in names:
        print(f"| {a} | " + " | ".join(str(conf[a][h]) for h in names) + " |")
    print("saved", path, file=sys.stderr)


if __name__ == "__main__":
    main()
