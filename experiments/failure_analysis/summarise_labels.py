"""Summary of the labelled sample of Top-1 errors (README, Section 2.5) and the figure of representative cases. CPU only.

Shares of each primary cause and of each value of each field among the labelled cases, with 95 % Wilson intervals; the
labels set beside the automatic description of the same cases (the kind of the wrong sighting by its GT label and the
votes of the label rule, results/per_query.json; whether the first result is at or above the threshold of the index).
Representative cases: for each primary cause, the first three cases in case id order.

  uv run python summarise_labels.py      # -> results/labels_summary.json, results/figures/fig5_cases.jpg
"""
import collections
import csv
import math
import os

from PIL import Image, ImageDraw, ImageFont

import common
import labels

Z = 1.959963984540054
STRIP = (0, 96, 1150, 346)  # the row of the three main crops in a case image (case_images.py)


def wilson(k, n):
    if n == 0:
        return None
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def share(k, n):
    return dict(n=k, of=n, share=k / n if n else None, ci=wilson(k, n))


def figure(rows, path, per_cause=3):
    font = ImageFont.load_default(size=26)
    W, H, pad, head = 1150 // 2, 250 // 2, 14, 40
    causes = [c for c in labels.CAUSE_NAMES if any(r["primary_cause"] == c for r in rows)]
    canvas = Image.new("RGB", (3 * W + 4 * pad, len(causes) * (H + head + pad) + pad), (252, 252, 251))
    d = ImageDraw.Draw(canvas)
    names = {c[0]: c[1] for c in labels.CAUSES}
    for y, c in enumerate(causes):
        sel = [r for r in rows if r["primary_cause"] == c][:per_cause]
        y0 = pad + y * (H + head + pad)
        for x, r in enumerate(sel):
            im = Image.open(os.path.join(common.OUT, "cases", f"{r['case_id']}.jpg")).crop(STRIP).resize((W, H), Image.LANCZOS)
            x0 = pad + x * (W + pad)
            d.text((x0, y0 + 4), f"{names[c]}: {r['case_id']}", fill=(11, 11, 11), font=font)
            canvas.paste(im, (x0, y0 + head))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path, "JPEG", quality=82, optimize=True)
    return path


def main():
    raw_rows = sorted(labels.read_sheet(os.path.join(common.OUT, "labels_agent.csv")), key=lambda r: r["case_id"])
    rows = [labels.complete(r) for r in raw_rows]
    for r, raw in zip(rows, raw_rows):
        if raw["primary_cause"] != r["primary_cause"] or raw["viewpoint_same"] != r["viewpoint_same"]:
            raise SystemExit(f"{r['case_id']}: the derived fields of labels_agent.csv differ from labels.py")
    n = len(rows)
    out = dict(cases=n, primary_cause={c: share(sum(r["primary_cause"] == c for r in rows), n) for c in labels.CAUSE_NAMES},
               fields={f: {v: share(sum(r[f] == v for r in rows), n) for v in labels.ALLOWED[f]} for f in labels.FIELD_NAMES})
    out["fields"]["viewpoint_same"] = {v: share(sum(r["viewpoint_same"] == v for r in rows), n) for v in ("yes", "no", "unclear")}
    # resemblance regardless of the precedence
    out["look_alike_any"] = share(sum(r["similarity"] in ("1", "2") for r in rows), n)
    out["same_model"] = share(sum(r["similarity"] == "1" for r in rows), n)
    out["any_heavy_occlusion"] = share(sum(any(r[f"occlusion_{c}"] == "heavy" for c in ("query", "wrong", "correct")) for r in rows), n)
    out["any_occlusion"] = share(sum(any(r[f"occlusion_{c}"] != "none" for c in ("query", "wrong", "correct")) for r in rows), n)
    out["any_poor_crop"] = share(sum(any(r[f"truncated_{c}"] == "yes" or r[f"small_blurred_{c}"] == "yes"
                                         for c in ("query", "wrong", "correct")) for r in rows), n)
    out["view_change_any"] = share(sum(r["viewpoint_same"] == "no" for r in rows), n)
    # the labels beside the automatic description of the same cases
    sample = {r["case_id"]: r for r in csv.DictReader(open(os.path.join(common.OUT, "sample.csv")))}
    pq = common.from_columns(common.load_json("per_query.json")["registered"])
    kind = {c: pq[int(s["query_index"])]["top_kind"] for c, s in sample.items()}
    for r in rows:
        assert pq[int(sample[r["case_id"]]["query_index"])]["rank"] > 1
    by_b = collections.defaultdict(list)
    for r in rows:
        by_b["labelled" if int(r["wrong_label"]) >= 0 else "unlabelled"].append(r)
    out["by_wrong_label"] = {k: dict(cases=len(v), primary_cause={c: sum(r["primary_cause"] == c for r in v) for c in labels.CAUSE_NAMES},
                                     gt_doubt=share(sum(r["gt_doubt"] == "yes" for r in v), len(v)))
                             for k, v in sorted(by_b.items())}
    out["gt_doubt_by_automatic_kind"] = {k: dict(cases=sum(kind[r["case_id"]] == k for r in rows),
                                                 gt_doubt=sum(kind[r["case_id"]] == k and r["gt_doubt"] == "yes" for r in rows))
                                         for k in ("wrong", "unlabelled_query_vehicle", "unlabelled_other_vehicle", "unlabelled_no_gt")}
    above = {c: s["top_at_or_above_demo_threshold"] == "True" for c, s in sample.items()}
    out["first_result_at_or_above_demo_threshold"] = share(sum(above[r["case_id"]] for r in rows), n)
    out["primary_cause_at_or_above_demo_threshold"] = {c: sum(r["primary_cause"] == c and above[r["case_id"]] for r in rows)
                                                       for c in labels.CAUSE_NAMES}
    out["representative_cases"] = {c: [r["case_id"] for r in rows if r["primary_cause"] == c][:3] for c in labels.CAUSE_NAMES}
    print("saved", common.save_json(out, "labels_summary.json"))
    print("saved", figure(rows, os.path.join(common.OUT, "figures", "fig5_cases.jpg")))
    for c, v in out["primary_cause"].items():
        print(f"{c:16s} {v['n']:3d}  {100 * v['share']:5.1f} %  ({100 * v['ci'][0]:.1f}–{100 * v['ci'][1]:.1f})")
    print({k: (v["n"], round(v["share"], 3)) for k, v in out.items() if isinstance(v, dict) and "share" in v})
    print(out["by_wrong_label"], out["gt_doubt_by_automatic_kind"])


if __name__ == "__main__":
    main()
