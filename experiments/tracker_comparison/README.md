# Tracker comparison (§9.3.2)

This experiment compares five single-camera trackers on the same YOLO26x detection caches for CityFlowV2 (AI City Challenge 2022 Track 1): ByteTrack, BoT-SORT, OC-SORT, FastTrack and TrackTrack. The detector, tracker parameters and evaluation stay fixed, so only the tracker changes. It reproduces the tracker grid of `alt2_track_offline.py` and `arch_lib.py` at commit `f38b08f1c3fde08a8684129b99eee6343d97b733` (branch `poc/sam-and-yolo-pipeline`) and runs in its own locked environment.

For the full analysis (per-camera breakdown, c029 failure case, runtime, recommendation and limitations), see [`results/report.md`](results/report.md).

## Results

Setup: YOLO26x detections (Apple M2 MPS, float32, batch 1), Ultralytics default tracker settings, GT-masked evaluation at IoU 0.3. S02 uses c006–c009, frames 1–600. S05 uses c010, c016, c020, c025, c029 and c033, frames 1–1,000.

| Tracker | S02 IDF1 | S02 ID-sw | S05 IDF1 | S05 ID-sw | S05 IDs/GT | S05 ms/frame (M2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 95.99% | 18 | 92.21% | 56 | 1.230 | 1.98 |
| BoT-SORT | 98.31% | 15 | 94.43% | 35 | 1.165 | 2.10 |
| OC-SORT | 96.09% | 16 | 92.27% | 52 | 1.175 | 3.06 |
| FastTrack | 97.12% | 14 | **95.49%** | 22 | 1.122 | 2.58 |
| TrackTrack | **98.42%** | **1** | 93.73% | **21** | **1.115** | 2.38 |

Against the source CUDA FP16 run, |ΔIDF1| is at most 0.003 on S02 and at most 0.013 on S05 (OC-SORT −0.0125, FastTrack +0.0090). The S05 differences go in both directions, so they are not attributed to a single cause.

| File | Contents |
| --- | --- |
| [`results/S02_results.json`](results/S02_results.json), [`results/S05_results.json`](results/S05_results.json) | Everything for one scene. `config` holds the settings, `detection_caches` the cache size and `detect.py` stats per camera, `runs` one record per camera × tracker with all metrics, and `summary` one aggregate per tracker with the source-run reference and delta. |
| [`results/tracker_comparison.csv`](results/tracker_comparison.csv) | Final table with one row per scene × tracker, built from the `summary` blocks. |
| [`results/report.md`](results/report.md) | Results report. |
| `results/figures/S05_c029_fasttrack_vs_tracktrack_f<frame>.jpg` | GT 510 ID-switch example used in the report. |

### Aggregation

The `summary` blocks and the CSV follow the source rule in `alt2_track_offline.py`:

```python
agg = {k: float(np.sum(v) if "switches" in k else np.mean(v)) for k, v in per.items()}
```

- `num_switches` is summed over the cameras of a scene. `gt_tracks`, a count, is also summed.
- `idf1`, `idp`, `idr`, `recall`, `pred_ids_per_gt_track`, `dominant_id_coverage` and `ms_per_frame_this_machine` are unweighted means over cameras, so each camera has equal weight. They are not pooled over frames or GT tracks.
- Means are rounded to 6 decimals. `delta_idf1` is computed from the unrounded mean.
- `source_idf1` and `source_num_switches` are the CUDA FP16 values from `alt2_det_tracker_grid.json` at f38b08f, stored in `SOURCE_REFERENCE` in `track.py`. They are only filled in when a tracker has results for the scene's full camera subset.

## Selection rule (full run)

This rule was fixed before any scene-level result of the full run (`run_full.sh`, all cameras of S01–S05, full length, `results/full/`) was summarized. `summarize_full.py` applies it.

- **Primary metric: macro mean IDF1.** This is the unweighted mean of the 5 scenario means (S01–S05). Each scenario mean is the unweighted mean of IDF1 over its cameras, the same rule as `summarize_runs`. The tracker with the highest macro mean IDF1 is selected unless the tie rule applies.
- **Secondary metric: pooled IDF1 over all cameras.** It is computed as `2·ΣIDTP / (2·ΣIDTP + ΣIDFP + ΣIDFN)`. The counts are recovered per camera from the stored `idr` and `idp` and the number of GT boxes `n_gt` in frames 1..`n_frames` of `gt.txt`:
  - `IDTP = round(idr·n_gt)`
  - `IDFN = n_gt − IDTP`
  - `IDFP = round(IDTP/idp − IDTP)`

  It is reported, but it does not decide the selection.
- **Tie rule.** A paired bootstrap resamples cameras with replacement within each scenario, using the same draw for every tracker (2000 resamples, fixed seed). If the 95% percentile CI of the macro-mean IDF1 difference between the top two trackers includes 0, they are tied. Ties are broken in this order:
  1. Lower mean IDs/GT (`pred_ids_per_gt_track`).
  2. Fewer total ID switches, summed over all cameras.
  3. Faster ms/frame.

  The two means use the same macro rule as IDF1: the unweighted mean of scenario means. ms/frame on the shared server is noisy, so it is only the last resort.

## Setup

```bash
cd experiments/tracker_comparison
uv sync --locked
uv run --locked python track.py --check-trackers   # five lines ending in OK
```

The environment is Python 3.12 with pinned `numpy==1.26.4`, `ultralytics==8.4.199`, `lap==0.5.13` and `motmetrics==1.4.0`. Trackers run on CPU. If `lap` fails to build on macOS ARM64, do not substitute `lapx`, because ByteTrack and BoT-SORT use its assignment solver. Build `lap` from source (`brew install gcc`) or run on the HPC instead.

## Input data

| Input | Path | Notes |
| --- | --- | --- |
| Dataset | `../../dataset/AICity22_Track1_MTMC_Tracking/` | Set `CITYFLOW_DATASET` to use another location. |
| Video, GT | `<dataset>/validation/<SCENE>/<cam>/vdo.avi`, `.../gt/gt.txt` | GT columns 1–6 are `[frame, id, x, y, w, h]`. |
| Detection caches | `cache/dets/yolo26x/<SCENE>_<cam>.npy` + `.json` | Written by `detect.py`. Format: `float32 (N, 7)` `[frame, x, y, w, h, score, coco_cls]`, 1-based frames, score ≥ 0.1, car/bus/truck. The JSON records the requested and actual device, precision, batch size, GPU (if any), FPS, library versions, git commit and the weights' SHA-256. Git-ignored. |

## Run

```bash
# 1. Detection caches (MPS or CPU; the source used CUDA FP16 batch 8).
for c in c006 c007 c008 c009; do uv run --locked python detect.py --scen S02 --cam $c --max-frames 600; done
for c in c010 c016 c020 c025 c029 c033; do uv run --locked python detect.py --scen S05 --cam $c --max-frames 1000; done

# 2. Tracker grid -> results/<SCENE>_results.json and results/tracker_comparison.csv
uv run --locked python track.py --scene S02
uv run --locked python track.py --scene S05 --save-tracks     # tracks -> cache/tracks/

# Subset: new runs merge into the scene file; existing runs need --overwrite.
uv run --locked python track.py --scene S05 --cams c029 --trackers fasttrack --overwrite
# Debug run kept out of results/:
uv run --locked python track.py --scene S02 --cams c009 --trackers bytetrack --out cache/debug/S02_results.json

# 3. Rebuild only the CSV from the scene files (no tracker is run).
uv run --locked python track.py --summarize

# 4. Figures (need --save-tracks output).
uv run --locked python visualize.py id-switch            # -> results/figures/
uv run --locked python visualize.py frames --scene S05 --cam c029 \
  --tracks cache/tracks/S05_c029_fasttrack_f1000_tracks.json --frames 275 429   # -> cache/figures/
```

`track.py` stops if a cache covers fewer frames than requested. Note that `detect.py` defaults to a 300-frame smoke run.

## Running on a CUDA GPU (prepared; not yet run on a server)

There are two separate CUDA-server runs:

| Run | Detection cache | Tracking + evaluation | Output (Git-ignored) |
| --- | --- | --- | --- |
| **A** | existing Mac caches (MPS, float32, batch 1), copied to `cache/dets/yolo26x/` | CPU (`CUDA_VISIBLE_DEVICES=""`) | `cache/runs/A_mac_dets_cpu/S0x_results.json` |
| **B** | new caches from `detect.py --device cuda`: float32, batch 1, imgsz 640, conf 0.1, the same as the Mac | CPU | caches `cache/dets_cuda_fp32/yolo26x/`, results `cache/runs/B_cuda_fp32_dets/S0x_results.json` |

Run A must reproduce every metric of `results/S0x_results.json` apart from timing fields.

FP16 and larger batches are not part of either run.

```bash
# Run B: detection on the GPU into a separate cache directory, then CPU tracking
uv run --locked python detect.py --scen S02 --cam c009 --max-frames 600 --device cuda --out-dir cache/dets_cuda_fp32/yolo26x
uv run --locked python track.py --scene S02 --dets-dir cache/dets_cuda_fp32/yolo26x --out cache/runs/B_cuda_fp32_dets/S02_results.json
```

Safeguards and records:

- **`detect.py` device check.**
  - `--device` takes `auto|cuda|mps|cpu`; auto tries CUDA, then MPS, then CPU.
  - A requested device that is not available stops the script.
  - After the run, the script checks that Ultralytics actually ran on that device in float32. Otherwise it writes no cache.
  - It never overwrites an existing cache without `--overwrite`.
  - On CUDA it disables TF32 (only relevant on Ampere and newer).
  - The stats JSON records the actual device, GPU name, compute capability, PyTorch arch list, driver, CUDA/cuDNN versions, library versions, git commit and dirty flag, and the SHA-256 of `yolo26x.pt`.
- **`track.py` records.**
  - Each run's `dets` field is the cache file actually read.
  - Each invocation appends host, git state, package versions and `CUDA_VISIBLE_DEVICES` to `invocations` in the results JSON.
  - Results are only written to `results/` and the CSV when `--out` points there.

GPU support:

- **Locked environment.** `uv.lock` installs PyPI `torch 2.15.0`, which depends on the CUDA 13.2 runtime. Per the PyTorch 2.15 support matrix ([RFC #190385](https://github.com/pytorch/pytorch/issues/190385)), those builds cover compute capability 7.5 and newer.
- **GTX TITAN X (5.2, Maxwell).** It is therefore not covered. On it, Run B needs `torch 2.14.1+cu126` / `torchvision 0.29.1+cu126`, the last PyTorch with Maxwell wheels; all other packages stay at their `uv.lock` versions.
- **Recording.** This is a version deviation and is recorded in the stats and `invocations`.

Both statements must be confirmed on the machine with `torch.cuda.get_arch_list()`.

## Code

| File | Role |
| --- | --- |
| [`detect.py`](detect.py) | Writes one camera's YOLO26x detection cache and stats. It reproduces `alt1_detect_cache.py` (imgsz 640, conf ≥ 0.1, COCO classes 2/5/7) on MPS/CPU. |
| [`track.py`](track.py) | Main experiment: the tracker adapter (`Dets`, `make_tracker`, `track_step`, verbatim from `arch_lib.py`), the evaluation (`iou_matrix`, `eval_tracks_vs_gt`, verbatim from `common.py`), the scene-grid runner, the scene results JSON and the comparison CSV. |
| [`visualize.py`](visualize.py) | Supporting figures: `frames` (detections, GT and tracks on selected frames) and `id-switch` (the S05/c029 GT 510 FastTrack vs TrackTrack panels). |

Evaluation protocol (identical to `alt2_track_offline.py` and `common.py::eval_tracks_vs_gt`):

- Trackers are reset per camera and stepped on every frame 1..N, including frames without detections.
- `img=None` in `tracker.update()` disables global motion compensation, which suits static CCTV cameras.
- Matching uses IoU threshold 0.3, because CityFlowV2 GT boxes cover about twice the area of a tight box.
- GT masking: predictions that overlap no GT box at IoU ≥ 0.3 are dropped, because GT only annotates vehicles seen by at least two cameras.
- IDF1, IDP, IDR, recall and ID switches come from `motmetrics 1.4.0`.
  - `pred_ids_per_gt_track` is the mean number of predicted IDs matched to each GT track.
  - `dominant_id_coverage` is the mean share of a GT track's frames covered by its most frequent predicted ID.
- `ms_per_frame_this_machine` times only the tracker loop, on the Apple M2 CPU. The source HPC CPU speeds (`alt2b_tracker_speed.json`, S05) were:

  | Tracker | ms/frame |
  | --- | ---: |
  | ByteTrack | 0.95 |
  | BoT-SORT | 0.91 |
  | OC-SORT | 1.69 |
  | FastTrack | 1.18 |
  | TrackTrack | 1.07 |

## Layout

```text
tracker_comparison/
├── detect.py  track.py  visualize.py
├── pyproject.toml  uv.lock  .python-version  .gitignore  README.md
├── results/                          shared results (tracked)
│   ├── S02_results.json  S05_results.json
│   ├── tracker_comparison.csv
│   ├── report.md
│   └── figures/S05_c029_fasttrack_vs_tracktrack_f{0275,0285,0429,0443}.jpg
└── cache/                            local only (Git-ignored)
    ├── dets/yolo26x/                 <SCENE>_<cam>.npy + .json detection caches
    ├── tracks/                       <SCENE>_<cam>_<tracker>_f<N>_tracks.json
    ├── preliminary/                  S02/c009 300-frame cache, ByteTrack run, debug frames
    └── backup/                       original per-run JSONs, old summaries, pre-refactor code, Archive.zip
```

Naming: `<SCENE>` is the CityFlowV2 scenario (`S05`), `<cam>` the camera (`c029`) and `<tracker>` the lowercase Ultralytics name. `f<N>` in a run name means frames 1–N were evaluated, and `f<frame>` in an image name is a zero-padded 1-based frame index. A tracks file is a JSON array of `[frame, id, x, y, w, h, score, cls]` rows.

Git-ignored: `cache/`, model weights (`*.pt`, including `yolo26x.pt`), `.venv/`, `__pycache__/` and `.DS_Store`.

## Reorganization record

The 50 runs were executed on 2026-11-12 with the former `run.py`. They were then consolidated into the two scene files without re-running anything. Every setting and metric in the 50 original per-run JSONs was checked against the consolidated `runs` records: 1,413 checks with no mismatch. The `summary` values also matched the original summary JSONs. Detection caches were matched by SHA-256 at their new paths. All originals are kept in `cache/backup/`.

| Before | After |
| --- | --- |
| `run.py`, `tc_common.py`, `tc_tracker.py` | `track.py` (functions unchanged; adds the scene runner and JSON/CSV output) |
| `gen_cache.py` | `detect.py` (output moved to `cache/dets/yolo26x/`) |
| `inspect_frames.py`, `gen_c029_comparison.py` | `visualize.py` (`frames`, `id-switch`; output images are byte-identical) |
| `RESULTS.md` | `results/report.md` |
| `results/<SCENE>_<cam>[_f600]_<tracker>_f<N>.json` (50) | `runs` in `results/<SCENE>_results.json`; originals in `cache/backup/per_run/` |
| `results/S02_tracker_comparison_summary.json` | `cache/backup/S02_summary.json` |
| `results/section_932_combined_summary.json` | `cache/backup/S02_S05_summary.json` (reference values now in `track.py`) |
| `results/Archive.zip` | `cache/backup/Archive.zip` |
| `results/S05_<cam>_<tracker>_f1000_tracks.json` (30) | `cache/tracks/` |
| `results/S02_c009_bytetrack_f300{,_tracks}.json` | `cache/preliminary/` |
| `results/frames_inspect/f<frame>.jpg` | `cache/preliminary/S02_c009_bytetrack_f300/f<frame>.jpg` |
| `results/c029_comparison/cmp_f<frame>.jpg` | `results/figures/S05_c029_fasttrack_vs_tracktrack_f<frame>.jpg` |
| `../results/alt/dets/yolo26x/<SCENE>_<cam>.npy` | `cache/dets/yolo26x/<SCENE>_<cam>.npy` |
| `../results/alt/dets/yolo26x/S02_c009_f600.npy` | `cache/dets/yolo26x/S02_c009.npy` |
| `../results/alt/dets/yolo26x/stats_yolo26x_<SCENE>_<cam>_<N>_mac.json` | `cache/dets/yolo26x/<SCENE>_<cam>.json` |
| `../results/alt/dets/yolo26x/S02_c009.npy` (300 frames), `stats_yolo26x_S02_300_mac.json` | `cache/preliminary/S02_c009_f300.npy`, `.json` |

## Pending manual checks

- [ ] Owner: inspect `cache/preliminary/S02_c009_bytetrack_f300/` (ByteTrack on S02/c009, frames 1–299).
- [ ] Owner: inspect `results/figures/S05_c029_fasttrack_vs_tracktrack_*.jpg` (left FastTrack, right TrackTrack, cyan GT 510, magenta matched track).
