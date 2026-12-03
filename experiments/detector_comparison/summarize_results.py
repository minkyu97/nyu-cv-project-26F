"""Build or check the canonical detector table using completed per-model JSONs."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/benchmark"
DISPLAY_NAMES = {
    "yolo26x": "YOLO26x",
    "rtdetrv2-r50": "RT-DETRv2-R50",
    "dfine-x": "D-FINE-X",
    "yolo26x-o2o": "YOLO26x One-to-One",
    "rtdetrv2-r18": "RT-DETRv2-R18",
    "dfine-m": "D-FINE-M",
    "deimv2-native-s": "DEIMv2-S (native)",
    "ecdet-s": "ECDet-S",
    "ecdet-m": "ECDet-M",
    "rtdetrv4-m": "RT-DETRv4-M",
}
WARMUP_BATCHES = 4


def summarize(report):
    """Use measured warm frame counts and times, not an average of FPS values."""
    nms = report["selected_nms"]
    splits = report["split_metrics"]
    selected = splits[nms]
    if nms != max(splits, key=lambda k: splits[k]["S02"]["idf1"]):
        raise ValueError(f"NMS was not selected on S02: {report['model']}")
    s05 = selected["S05"]
    cameras = report["camera_results"]
    batches = [batch for cam in cameras.values() for batch in cam["timings"][WARMUP_BATCHES:]]
    frames = sum(batch[0] for batch in batches)
    decode = sum(batch[1] for batch in batches)
    inference = sum(batch[2] for batch in batches)
    scores = [cam["settings"][nms] for key, cam in cameras.items() if key.startswith("S05/")]
    return dict(
        model=report["model"],
        nms=nms,
        s02=selected["S02"]["idf1"],
        s05=s05["idf1"],
        r30=s05["all"]["recall"]["0.30"],
        r50=s05["all"]["recall"]["0.50"],
        r75=s05["all"]["recall"]["0.75"],
        small50=s05["small"]["recall"]["0.50"],
        fps=frames / (decode + inference),
        decode_ms=1000 * decode / frames,
        detector_ms=1000 * inference / frames,
        misses=int(sum(v["num_misses"] for v in scores)),
        switches=int(sum(v["num_switches"] for v in scores)),
        fp=int(sum(v["num_false_positives"] for v in scores)),
        native=splits["None"]["S05"]["idf1"],
        nms04=splits["0.4"]["S05"]["idf1"],
        nms06=splits["0.6"]["S05"]["idf1"],
        jitter=s05["center_jitter"]["mean"],
        area=s05["box_area_ratio"]["mean"],
        dtype=report["dtype"],
    )


def read_runs(scope, expected_frames):
    directory = RESULTS / "runs" / scope
    if {p.stem for p in directory.glob("*.json")} != set(DISPLAY_NAMES):
        raise ValueError(f"Incomplete {scope} model set: {directory}")
    rows = []
    for model in DISPLAY_NAMES:
        report = json.loads((directory / f"{model}.json").read_text())
        if report["model"] != model or report["scope"] != scope:
            raise ValueError(f"Unexpected model or scope in {model}.json")
        if sum(cam["frames"] for cam in report["camera_results"].values()) != expected_frames:
            raise ValueError(f"Incomplete {scope} frame count for {model}")
        rows.append(summarize(report))
    return rows


def render_table(rows):
    header = [
        "| Detector | NMS IoU | S02 IDF1 (selection) | S05 IDF1 | Recall @ IoU 0.50 | Small-box recall | Warm FPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: -r["s05"]):
        name = DISPLAY_NAMES[row["model"]]
        nms = row["nms"] if row["nms"] == "None" else f"{float(row['nms']):.2f}"
        header.append(
            f"| {name} | {nms} | {row['s02']:.2%} | {row['s05']:.2%} | {row['r50']:.2%} | {row['small50']:.2%} | {row['fps']:.1f} |"
        )
    return "\n".join(header)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="Regenerate the summary JSON and README table")
    args = parser.parse_args()
    summary = {"full": read_runs("full", 8400), "screen": read_runs("screen", 400)}
    summary_file = RESULTS / "summary.json"
    readme = HERE / "README.md"
    before, remainder = readme.read_text().split("<!-- BENCHMARK TABLE START -->", 1)
    current, after = remainder.split("<!-- BENCHMARK TABLE END -->", 1)
    table = render_table(summary["full"])
    if args.update:
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")
        readme.write_text(
            before + "<!-- BENCHMARK TABLE START -->\n" + table + "\n<!-- BENCHMARK TABLE END -->" + after
        )
    elif json.loads(summary_file.read_text()) != summary or current.strip() != table:
        raise SystemExit("Summary or README table does not match measured JSON; run with --update after review.")
    print("Verified 10 full and 10 screen runs and canonical comparison table.")


if __name__ == "__main__":
    main()
