"""Verify and summarize the complete S02/S05 follow-up against the subset."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path
from statistics import mean

from summarize_results import DISPLAY_NAMES, summarize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/full-validation"
BASELINE = HERE / "results/benchmark/runs/full"
MODELS = ("rtdetrv2-r50", "dfine-x", "rtdetrv4-m", "ecdet-s")
EXPECTED = {"full": {"S02": (4, 2400), "S05": (6, 6000)}, "full-validation": {"S02": (4, 8109), "S05": (19, 73845)}}


def read_report(directory, model):
    path = directory / f"{model}.json"
    if not path.is_file():
        path = directory / model / "result.json"
    return json.loads(path.read_text()), path


def verify(report, model, scope):
    """Check completion, camera coverage, and S02-selected NMS."""
    if report["model"] != model or report["scope"] != scope:
        raise ValueError(f"Unexpected report for {model}: {report['model']}, {report['scope']}")
    expected = EXPECTED[scope]
    if set(report["windows"]) != set(expected):
        raise ValueError(f"Unexpected scenes for {model}")
    cameras = report["camera_results"]
    if any(start != 1 or end < start for entries in report["windows"].values() for start, end in entries.values()):
        raise ValueError(f"Unexpected frame range for {model}")
    windows = {
        f"{scene}/{camera}": end - start + 1
        for scene, entries in report["windows"].items()
        for camera, (start, end) in entries.items()
    }
    if set(cameras) != set(windows) or set(cameras) != set(report["input_sha256"]):
        raise ValueError(f"Incomplete camera output for {model}")
    for scene, (num_cameras, num_frames) in expected.items():
        counts = [v["frames"] for key, v in cameras.items() if key.startswith(scene + "/")]
        if len(counts) != num_cameras or sum(counts) != num_frames:
            raise ValueError(f"Incomplete scene {scene} for {model}")
    if any(cameras[key]["frames"] != count for key, count in windows.items()):
        raise ValueError(f"Frame window mismatch for {model}")
    return summarize(report)


def collect(baseline_dir, full_dir):
    rows = []
    shared_windows = None
    for model in MODELS:
        previous, _ = read_report(baseline_dir, model)
        current, _ = read_report(full_dir, model)
        old, new = verify(previous, model, "full"), verify(current, model, "full-validation")
        windows = (previous["windows"], current["windows"])
        if shared_windows is None:
            shared_windows = windows
        elif windows != shared_windows:
            raise ValueError(f"Compared cameras or frame ranges differ for {model}")
        for key in ("weights", "device", "dtype", "batch", "gpu", "torch"):
            if previous.get(key) != current.get(key):
                raise ValueError(f"Inconsistent benchmark configuration for {model}: {key}")
        cameras = current["camera_results"]
        old_keys = {key for key in previous["camera_results"] if key.startswith("S05/")}
        s05 = {key: v["settings"][new["nms"]]["idf1"] for key, v in cameras.items() if key.startswith("S05/")}
        if not old_keys.issubset(s05):
            raise ValueError(f"Original S05 cameras missing for {model}")
        rows.append(
            {
                "model": model,
                "subset": old,
                "full": new,
                "delta_s05_idf1_pp": 100 * (new["s05"] - old["s05"]),
                "full_s05_at_old_nms": current["split_metrics"][old["nms"]]["S05"]["idf1"],
                "frame_counts": {"subset": 8400, "full": 81954},
                "camera_counts": {"subset": 10, "full": 23},
                "s05_original_cameras": mean(v for key, v in s05.items() if key in old_keys),
                "s05_additional_cameras": mean(v for key, v in s05.items() if key not in old_keys),
                "s05_camera_idf1": s05,
                "full_camera_warm_fps": {k: v["detector_warm_fps"] for k, v in cameras.items()},
                "resume_history": current.get("resume_history", []),
            }
        )
    return sorted(rows, key=lambda r: -r["full"]["s05"])


def render_table(rows):
    lines = [
        "| Detector | Subset NMS | Full NMS | Subset S05 IDF1 | Full S05 IDF1 | Change (pp) | Full IDF1 at subset NMS | Subset FPS | Full FPS | Full small-box recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        old, new = row["subset"], row["full"]
        lines.append(
            f"| {DISPLAY_NAMES[row['model']]} | {old['nms']} | {new['nms']} | {old['s05']:.2%} | "
            f"{new['s05']:.2%} | {row['delta_s05_idf1_pp']:+.2f} | {row['full_s05_at_old_nms']:.2%} | "
            f"{old['fps']:.1f} | {new['fps']:.1f} | {new['small50']:.2%} |"
        )
    return "\n".join(lines)


def render_overview(rows):
    lines = [
        "| Detector | Subset S05 IDF1 | Full S05 IDF1 | Change (pp) | Full warm FPS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        old, new = row["subset"], row["full"]
        lines.append(
            f"| {DISPLAY_NAMES[row['model']]} | {old['s05']:.2%} | {new['s05']:.2%} | "
            f"{row['delta_s05_idf1_pp']:+.2f} | {new['fps']:.1f} |"
        )
    return "\n".join(lines)


def verify_overview(rows, update=False):
    readme = HERE / "README.md"
    start, end = "<!-- FULL VALIDATION TABLE START -->", "<!-- FULL VALIDATION TABLE END -->"
    before, remainder = readme.read_text().split(start, 1)
    current, after = remainder.split(end, 1)
    table = render_overview(rows)
    if update:
        readme.write_text(before + start + "\n" + table + "\n" + end + after)
    elif current.strip() != table:
        raise SystemExit("Full-validation README table differs from measured JSON; use --update after review.")


def render_report(rows):
    lines = [
        "# Full S02/S05 validation",
        "",
        "All 23 cameras: 8,109 S02 frames and 73,845 S05 frames (81,954 total per configuration).",
        "The tracker and evaluator are fixed; external NMS is selected independently on S02 in each scope.",
        "",
        "## Comparison with the 8,400-frame subset",
        "",
        render_table(rows),
        "",
        "## Camera coverage and identity errors",
        "",
        "| Detector | Original 6 S05 cameras (full clips) | Additional 13 S05 cameras | All 19 S05 cameras | ID switches | Misses | GT-masked FP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        new = row["full"]
        lines.append(
            f"| {DISPLAY_NAMES[row['model']]} | {row['s05_original_cameras']:.2%} | "
            f"{row['s05_additional_cameras']:.2%} | {new['s05']:.2%} | {new['switches']:,} | "
            f"{new['misses']:,} | {new['fp']:,} |"
        )
    lines.extend(
        [
            "",
            "## Full S05 camera-level IDF1",
            "",
            "| Camera | " + " | ".join(DISPLAY_NAMES[r["model"]] for r in rows) + " |",
            "| --- | " + " | ".join("---:" for _ in rows) + " |",
        ]
    )
    for camera in sorted(rows[0]["s05_camera_idf1"]):
        lines.append("| " + camera + " | " + " | ".join(f"{r['s05_camera_idf1'][camera]:.2%}" for r in rows) + " |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "FPS measures the warm detector path, not end-to-end throughput. These are diagnostic, GT-masked single-camera IDF1 scores, not official MTMC evaluation. The full validation includes the original subset, so it is not an independent test set. Only the four shortlisted configurations were evaluated in this follow-up.",
            "",
        ]
    )
    for row in rows:
        if row["resume_history"]:
            camera, fps = min(row["full_camera_warm_fps"].items(), key=lambda item: item[1])
            lines.append(
                f"- {DISPLAY_NAMES[row['model']]} resumed from checksum-verified completed camera results. Its slowest camera ({camera}, {fps:.2f} FPS) remains in the reported throughput; shared-cluster timing variability limits architecture-only speed claims."
            )
    return "\n".join(lines).rstrip() + "\n"


def verify_inputs(dataset):
    """Check the full extracted dataset files against the source ZIP member manifest."""
    manifest = json.loads((RESULTS / "dataset-manifest.json").read_text())
    for member in manifest["members"]:
        path = dataset / member["path"]
        if path.stat().st_size != member["size"]:
            raise ValueError(f"Input size mismatch: {path}")
        crc = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                crc = zlib.crc32(chunk, crc)
        if crc != member["crc32"]:
            raise ValueError(f"Input CRC mismatch: {path}")
    print(f"Verified {len(manifest['members'])} extracted video, GT and metadata files.")


def log_runs(rows, full_dir, args):
    import wandb

    from log_wandb import benchmark_runs

    args.wandb_dir.mkdir(parents=True, exist_ok=True)
    settings = wandb.Settings(
        disable_git=True, save_code=False, console="off", x_disable_stats=True, x_disable_meta=True
    )
    for row in rows:
        report, path = read_report(full_dir, row["model"])
        _, _, config, summary, _ = next(benchmark_runs(report))
        old, new = row["subset"], row["full"]
        config.update(
            total_frames=81954,
            camera_count=23,
            comparison_scope="8400-frame-subset",
            subset_nms=old["nms"],
            resume_history=row["resume_history"],
        )
        summary.update(
            {
                "subset/S02/idf1": old["s02"],
                "subset/S05/idf1": old["s05"],
                "subset/detector_warm_fps": old["fps"],
                "delta/S05/idf1_pp": row["delta_s05_idf1_pp"],
                "full/S05/idf1_at_subset_nms": row["full_s05_at_old_nms"],
                "full/S05/idf1": new["s05"],
                "full/detector_warm_fps": new["fps"],
            }
        )
        summary.update({f"{camera}/detector_warm_fps": fps for camera, fps in row["full_camera_warm_fps"].items()})
        run_id = hashlib.sha256(path.read_bytes() + args.group.encode()).hexdigest()[:12]
        with wandb.init(
            entity=args.entity,
            project=args.project,
            group=args.group,
            job_type="evaluation",
            name=row["model"],
            id=run_id,
            resume="allow" if args.wandb == "online" else None,
            config=config,
            mode=args.wandb,
            dir=str(args.wandb_dir.resolve()),
            settings=settings,
        ) as run:
            run.log(summary)
            run.summary.update(summary)
        print(f"W&B {args.wandb}: {row['model']} {run_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE)
    parser.add_argument("--full-dir", type=Path, default=RESULTS / "runs")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--update", action="store_true", help="Regenerate the comparison JSON and Markdown")
    parser.add_argument("--verify-inputs", type=Path, help="Verify the complete extracted dataset against the manifest")
    parser.add_argument("--wandb", choices=["online", "offline"])
    parser.add_argument("--entity")
    parser.add_argument("--project")
    parser.add_argument("--group", default="detector-full-validation")
    parser.add_argument("--wandb-dir", type=Path)
    args = parser.parse_args()
    if args.wandb and not all((args.entity, args.project, args.wandb_dir)):
        parser.error("W&B logging requires --entity, --project and --wandb-dir")
    if args.verify_inputs:
        verify_inputs(args.verify_inputs)
    rows = collect(args.baseline_dir, args.full_dir)
    summary, report = args.out / "summary.json", args.out / "README.md"
    if args.update:
        args.out.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        report.write_text(render_report(rows))
    elif json.loads(summary.read_text()) != rows or report.read_text() != render_report(rows):
        raise SystemExit("Full-validation summary or report differs from measured JSON; use --update after review.")
    if args.out.resolve() == RESULTS:
        verify_overview(rows, args.update)
    print("Verified four 81,954-frame reports and the subset comparison.")
    if args.wandb:
        log_runs(rows, args.full_dir, args)


if __name__ == "__main__":
    main()
