# Cross-Camera Vehicle Re-Identification Using Visual Features and Temporal Tracking

Given a single photo of a vehicle, the system searches multi-camera CCTV footage (CityFlowV2) and returns when and where that vehicle appears. The pipeline detects vehicles, tracks them within each camera, matches tracks against the query photo with Re-ID embeddings, and links sightings across cameras using synchronized timestamps. The full plan is in `proposal.md`.

## Dataset

The project uses CityFlowV2 (AI City Challenge 2022, Track 1: MTMC Tracking).

| Source | Link |
|---|---|
| Official | https://www.aicitychallenge.org/2022-data-and-evaluation/ |
| Mirror (Google Drive) | https://drive.google.com/file/d/1MN7mjWlo9AIDg_GVSnN-QnDBBni4z8OD/view?usp=sharing |

- Extract the archive so that the data is located at `dataset/AICity22_Track1_MTMC_Tracking/` in the repository root.

Expected layout:
```
dataset/AICity22_Track1_MTMC_Tracking/
├── train/        # S01, S03, S04
├── validation/   # S02, S05
├── test/         # S06
├── cam_framenum/
├── cam_loc/
├── cam_timestamp/
├── eval/
└── list_cam.txt
```

## Experiments

Each experiment lives in its own directory, `experiments/<experiment_name>/`, which holds its code, environment files and results.

## Search index (`vehicle_search/`)

`vehicle_search/` is the offline indexing pipeline of the system, packaged as an installable uv project: detection, per-camera tracking, tracklet filtering, crop selection and Re-ID embedding, with one embedding per sighting stored in an index directory that the search demo reads. Its README specifies the index format, the configuration and the stage caches. The default configuration detects with YOLO26x, applies class-agnostic NMS at IoU 0.40 and tracks with BoT-SORT, the combination chosen by the search accuracy of its index in `experiments/detector_tracker_search`.

- Build an index: `cd vehicle_search && uv sync && uv run python -m vehicle_search.build_index --config configs/default.toml --scenarios S05 --out cache/indexes/s05_yolo26x_botsort`
- Use it from an experiment: `uv add --editable ../../vehicle_search` in `experiments/<experiment_name>/`

## Search demo (`demo/`)

`demo/` is the Gradio user interface of the system, a uv project that depends on `vehicle_search`: one photo of a vehicle, cropped to the vehicle, is searched in an index and the sightings are listed by similarity with their camera, synchronized time and supporting frames, or "Not found" below the matching threshold. The Timeline tab offers the suggested timelines of the query (for an index with a linking) and shows the chosen or confirmed sightings by camera on synchronized time, where they can be confirmed or removed, and plays the footage of the timeline: each sighting cut from the video of its camera with the box of the tracked vehicle, one after another. Its README describes the options, the screen and its states, and the verification.

- Start it: `cd demo && uv sync && uv run python app.py --index ../vehicle_search/cache/indexes/s05_yolo26x_botsort` (an index built with the fine-tuned embedder also needs `--checkpoint <file>.pt`), then open `http://127.0.0.1:7860`

## Python environment (uv)

Python environments are managed with [uv](https://docs.astral.sh/uv/), one project per experiment directory.

### Installing uv

Look at the [installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### Workflow
| Task | Command |
|---|---|
| Create a new experiment project | `cd experiments && uv init <experiment_name>` |
| Add a package | `uv add <package>` (instead of `pip install <package>`) |
| Remove a package | `uv remove <package>` |
| Sync the lock file and environment | `uv sync` |
| Run a script | `uv run <script>` |

- All commands except `uv init` are run inside `experiments/<experiment_name>/`.
- Run `uv sync` after every package installation, update or removal, so that `uv.lock` and the local `.venv` stay consistent.
- Commit `pyproject.toml`, `uv.lock` and `.python-version`.