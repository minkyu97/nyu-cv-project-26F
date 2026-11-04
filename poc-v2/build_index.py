"""Offline indexing for the Gradio demo (run once per set of cameras; see README.md).

Examples (from poc-v2/):
  # CityFlowV2 S05, all 19 cameras, first 1000 frames (100 s) each  (~10 min on the laptop GPU)
  ./run_safe.sh 10G logs/demo_index.log .venv/bin/python build_index.py --scen S05 --max-frames 1000 --out index/S05_1000
  # a few cameras only
  .venv/bin/python build_index.py --scen S05 --cams c016 c017 c018 c020 c021 --max-frames 400 --out index/S05_small
  # arbitrary videos (no GT, no ROI, no time prior): one file per camera, optional start offsets in seconds
  .venv/bin/python build_index.py --videos a.mp4 b.mp4 --offsets 0 12.5 --fps 10 --out index/my_videos
"""
import argparse
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never let ultralytics pip-install into the environment

import core  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--scen", default="S05", help="CityFlowV2 scenario (ignored with --videos)")
ap.add_argument("--cams", nargs="*", default=None, help="cameras of --scen (default: all)")
ap.add_argument("--videos", nargs="*", default=None, help="arbitrary video files, one per camera")
ap.add_argument("--offsets", nargs="*", type=float, default=None, help="start time (s) of each --videos file")
ap.add_argument("--fps", type=float, default=10.0, help="frame rate of --videos")
ap.add_argument("--max-frames", type=int, default=1000, help="frames per camera to index, from the start of each video")
ap.add_argument("--out", required=True, help="index directory (index.npz + index.json)")
ap.add_argument("--reid", default="ft_siglip2b_s134", help="Re-ID model (reid_models.py); default: recommended fine-tuned SigLIP2-B")
ap.add_argument("--detector", default="yolo26x", help="yolo26x (default) | dfine-x | ... (arch_lib.DETECTORS)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--tracker", default="botsort")
ap.add_argument("--crops", type=int, default=5, help="crops per sighting")
ap.add_argument("--min-len", type=int, default=10, help="drop sightings shorter than this (frames)")
ap.add_argument("--tau", type=float, default=None, help="clustering threshold (default: S02-tuned value of --reid, 0.75)")
ap.add_argument("--gpu-fraction", type=float, default=0.6)
a = ap.parse_args()
core.build_index(a.out, a.scen, a.cams, a.max_frames, a.videos, a.offsets, a.fps, a.reid, a.detector, a.imgsz, a.tracker,
                 a.crops, a.min_len, a.tau, a.gpu_fraction)
