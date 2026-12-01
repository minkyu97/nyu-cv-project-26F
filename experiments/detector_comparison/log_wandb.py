"""Record CityFlow benchmark metrics in offline W&B runs for later sync."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import wandb


def recovery_metrics(counts):
    before = counts["same_id"] + counts["different_id"] + counts["missing_after"]
    total = before + counts["missing_before"]
    metrics = dict(counts, tracked_before=before, eligible_gt=total)
    if before:
        metrics["same_id_rate"] = counts["same_id"] / before
    if total:
        metrics["same_id_rate_all_eligible"] = counts["same_id"] / total
    return metrics


def tracker_runs(report):
    for name, result in report["methods"].items():
        config = dict(
            result["config"],
            detector=report["detector"],
            frames=report["frames"],
            gap_match_iou=report["match_iou"],
            return_within_frames=report["return_within_frames"],
        )
        summary = {f"{scene}/idf1": values["idf1"] for scene, values in result["scenes"].items()}
        summary["tracker_ms_per_frame"] = result["tracking_ms_per_frame"]
        gap_rows = [dict(recovery_metrics(counts), gap_frames=int(gap)) for gap, counts in result["gaps"].items()]
        for scene, values in result["scenes"].items():
            for gap in result["gaps"]:
                counts = Counter()
                for camera in values["cameras"].values():
                    counts.update(camera["gaps"][gap])
                summary.update({f"{scene}/gap_{gap}/{key}": value for key, value in recovery_metrics(counts).items()})
        yield name, "tracker-gap", config, summary, gap_rows


def detector_runs(report):
    provenance = report["provenance"]
    for name, result in report["models"].items():
        config = {key: provenance[key] for key in ("device", "dtype", "batch_size")}
        if "lock_sha256" in provenance:
            config["lock_sha256"] = provenance["lock_sha256"]
        config["gpu"] = provenance.get("gpu", provenance["device"])
        config.update(
            model=name, weights=result["weights"], tracker="botsort", nms_iou=result["class_agnostic_nms_iou"]
        )
        summary = {}
        warm_frames, warm_seconds = 0, 0.0
        for scene, values in result["scenarios"].items():
            summary[f"{scene}/idf1"] = values["observed"]["botsort/idf1"]
            summary[f"{scene}/recall"] = values["observed"]["det_recall@0.25"]
            for camera, metrics in values["cameras"].items():
                summary[f"{scene}/{camera}/idf1"] = metrics["botsort/idf1"]
                frames = metrics["frames"] - 4 * provenance["batch_size"]
                fps = metrics.get("fps_warm")
                if frames > 0 and fps:
                    warm_frames += frames
                    warm_seconds += frames / fps
        if warm_seconds:
            summary["detector_warm_fps"] = warm_frames / warm_seconds
        summary["has_vehicle_gt_hit"] = any(
            values["observed"]["det_recall@0.25"] > 0 for values in result["scenarios"].values()
        )
        yield name, "detector-shortlist", config, summary, []


def analysis_runs(report):
    for name, result in report["methods"].items():
        config = dict(
            protocol=report["protocol"],
            nms_iou=result["nms_iou"],
            track_buffer=result.get("track_buffer"),
            camera_scope=sorted(result["cameras"]),
            detection_sha256=report["detection_sha256"],
        )
        summary = {f"{scene}/idf1": score for scene, score in result["macro_idf1"].items()}
        summary.update({f"{key}/idf1": value["idf1"] for key, value in result["cameras"].items()})
        for scene in result["macro_idf1"]:
            cameras = [camera for key, camera in result["cameras"].items() if key.startswith(scene + "/")]
            for metric in ("num_switches", "num_misses", "num_false_positives", "idfp", "idfn"):
                summary[f"{scene}/{metric}"] = sum(camera[metric] for camera in cameras)
        # Keep a single-camera evaluator probe out of full-subset comparison charts.
        group = "detector-analysis"
        if len(result["cameras"]) == 1:
            group = "detector-buffer-analysis" if result.get("track_buffer") else "detector-metric-sensitivity"
        yield name, group, config, summary, []


def benchmark_runs(report):
    """Log completed benchmarks, grouped by scope and device."""
    nms = report["selected_nms"]
    config = {key: report[key] for key in ("model", "scope", "device", "dtype", "batch", "windows")}
    config.update(
        gpu=report.get("gpu", "Apple MPS" if report["device"] == "mps" else report["device"]),
        weights=report.get("weights"),
        archive="cached-box-replay" if report.get("archive") else None,
        tracker="botsort",
        nms_iou=None if nms == "None" else float(nms),
    )
    summary = {}
    for scene, metrics in report["split_metrics"][nms].items():
        summary[f"{scene}/idf1"] = metrics["idf1"]
        for group in ("all", "small", "large"):
            for iou, rate in metrics[group]["recall"].items():
                summary[f"{scene}/{group}_recall_iou_{iou}"] = rate
        for setting, split in report["split_metrics"].items():
            summary[f"{scene}/idf1_nms_{setting}"] = split[scene]["idf1"]
    warm_frames, warm_seconds = 0, 0.0
    for camera, values in report["camera_results"].items():
        summary[f"{camera}/idf1"] = values["settings"][nms]["idf1"]
        for metric in ("num_switches", "num_misses", "num_false_positives"):
            summary[f"{camera}/{metric}"] = values["settings"][nms][metric]
        for count, decode, infer in values["timings"][4:]:
            warm_frames += count
            warm_seconds += decode + infer
    summary["frames"] = sum(v["frames"] for v in report["camera_results"].values())
    if warm_seconds:
        summary["detector_warm_fps"] = warm_frames / warm_seconds
    group = f"detector-benchmark-{report['scope']}-{report['device']}"
    yield report["model"], group, config, summary, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--dir", type=Path, required=True, help="Directory for offline W&B runs")
    parser.add_argument("--group-suffix", default="", help="Optional experiment label appended to each run group")
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    settings = wandb.Settings(
        disable_git=True, save_code=False, console="off", x_disable_stats=True, x_disable_meta=True
    )
    for file in args.reports:
        data = file.read_bytes()
        report = json.loads(data)
        if "camera_results" in report:
            if "split_metrics" not in report or "selected_nms" not in report:
                raise ValueError(f"Incomplete benchmark report: {file}")
            runs = benchmark_runs(report)
        elif "macro_idf1" in next(iter(report.get("methods", {}).values()), {}):
            runs = analysis_runs(report)
        else:
            runs = tracker_runs(report) if "methods" in report else detector_runs(report)
        for name, group, config, summary, gap_rows in runs:
            if args.group_suffix:
                group = f"{group}-{args.group_suffix}"
            run_id = hashlib.sha256(data + name.encode() + group.encode()).hexdigest()[:12]
            with wandb.init(
                project="cityflow-vehicle-reid",
                name=name,
                id=run_id,
                group=group,
                job_type="evaluation",
                config=config,
                mode="offline",
                dir=str(args.dir.resolve()),
                settings=settings,
            ) as run:
                if gap_rows:
                    run.define_metric("gap_frames")
                    run.define_metric("same_id_rate*", step_metric="gap_frames")
                    for row in gap_rows:
                        run.log(row)
                        summary.update(
                            {
                                f"gap_{row['gap_frames']}/{key}": value
                                for key, value in row.items()
                                if key != "gap_frames"
                            }
                        )
                run.summary.update(summary)


if __name__ == "__main__":
    main()
