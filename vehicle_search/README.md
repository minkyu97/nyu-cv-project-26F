# vehicle_search: indexing pipeline and search

`vehicle_search` builds the search index of the vehicle search system from CityFlowV2 video. Given one photo of a vehicle, the system ranks the **sightings** in the index, where a sighting is one tracklet of a vehicle in one camera. The index holds one embedding per sighting together with its camera, synchronized time span, per-frame boxes and a thumbnail.

```
video ─► detection ─► tracking ─► tracklet filter ─► candidate crops ─► crop embeddings ─► selection + aggregation ─► index
         (GPU)        (CPU)        (CPU)              (CPU)              (GPU)               (CPU)

photo ─► embedding ─► scores against all sightings ─► filters, threshold, ranking ─► ranked sightings or "Not found"   (search.py)

index ─► linking of the sightings into groups (hypothesised vehicles) ─► groups.json in the index   (link.py, optional, offline)
GT of a training scenario ─► camera-pair travel-time table ─► priors/   (range_prior.py; the time gate `range` of link.py)
scores ─► groups ranked by a group score ─► suggested timelines   (suggest.py)
```

The package has three kinds of consumers:

| Consumer | Uses |
|---|---|
| Search demo | `search.Searcher` (Section 7); reads the index directory, and the videos only for the supporting frames of a result |
| Detector × tracker comparison | `build_index.build()` with one configuration per combination; detections are computed once per detector and every tracker replays the cached boxes |
| Matching method and "Not found" threshold experiments | `load_index()`, `search.score()` and `search.search_embedding()` (the scoring of the demo), plus the optional `gt_labels.json` of an index built with `--gt-labels` |
| Timeline suggestions (demo) and the linking experiment (`experiments/timeline_linking`) | `link.link()` and `python -m vehicle_search.link`, which write the optional linking into an index, and `suggest.suggest()` (Section 8) |

The stages follow the detected-tracklet setup of `experiments/crop_selection` (its README, Sections 2 and 7) and reproduce its tracklets and photo-search accuracy (Section 6).

---

## 1. Installation and use

The directory is a uv project with an installable package of the same name (Python 3.12, torch 2.10.0 with CUDA 12.8 on Linux and Windows, transformers 5.22.1, ultralytics 8.4.199).

```bash
cd vehicle_search
uv sync
uv run python -m vehicle_search.build_index --config configs/default.toml --scenarios S05 --out cache/indexes/s05_yolo26x_botsort
```

The indexes `s05_default` and `s05_finetuned` named in Sections 6 and 7 were built with the earlier default configuration (YOLO26x + ByteTrack without extra NMS, Section 6.1); the command above, with the current defaults, writes an index of its own.

| Option | Meaning |
|---|---|
| `--config` | TOML configuration (default `configs/default.toml`, Section 3) |
| `--scenarios` | One or more scenarios (`S01` … `S06`); an index may hold several |
| `--out` | Index directory (default `cache/indexes/<config name>_<scenarios>[_<cameras>][_f<first>-<last>]`, so that a subset build does not replace the full index); must not exist yet, be empty or hold an index, which is then replaced |
| `--cameras` | Only these cameras (subsets for tests) |
| `--frames FIRST LAST` | Only this 1-based, inclusive frame range, 1 ≤ FIRST ≤ LAST (subsets for tests) |
| `--gt-labels` | Also write `gt_labels.json` (evaluation only; needs GT, so not for S06) |

- The dataset is expected at `../dataset/AICity22_Track1_MTMC_Tracking` (the repository's `dataset/`); `[paths]` in the configuration changes this.
- The YOLO26x weights are read from `weights/yolo26x.pt` and downloaded from the official ultralytics release if the file is missing. Hugging Face models are downloaded at their pinned revisions.
- Detection and embedding run on CUDA when available (fp16) and on the CPU otherwise (fp32).
- Before any stage runs, the build checks the output path, the frame range, that the scenario names are known and distinct, that the requested cameras exist and have a time offset in `cam_timestamp/<scenario>.txt`, a readable `roi.jpg` and a readable video whose frame count is not below the first frame of `--frames`, and, with `--gt-labels`, that every camera has a GT file.

**Python API.** A build from Python takes the same configuration as a nested dictionary:

```python
from vehicle_search import build_index, config

cfg = config.load_config("configs/default.toml", overrides={"detector": {"name": "rtdetrv2_r50"}, "tracker": {"name": "bytetrack"}})
build_index.build(cfg, ["S02"], "cache/indexes/s02_rtdetrv2_bytetrack", with_gt=True)
```

The crop extraction runs in worker processes started with the `spawn` method, so a script that calls `build()` needs the usual `if __name__ == "__main__":` guard.

**Use from another uv project** of this repository (for example `experiments/<name>/`): `uv add --editable ../../vehicle_search`. uv does not take over the `[tool.uv.index]` and `[tool.uv.sources]` tables of a dependency, so the dependent project declares the same CUDA 12.8 index for torch and torchvision as `pyproject.toml` here. With an editable install the default paths still resolve to the repository's `dataset/` and to `vehicle_search/cache/`.

**Tests.** `uv run pytest` runs the fast CPU tests (NMS, tracklet filter, synchronized time, crop selection and aggregation, index round trip and validation, cache keys, configuration, input checks of a build, truncated videos, `load_for_index`, the search API on a synthetic index with a stand-in embedder, the linking and its storage, the time gate `range` and its table, the suggestions); only `test_load_for_index.py` imports torch, and it does not use the GPU. `uv run pytest -m slow` runs the embedder tests, which download the SigLIP2 weights and use the GPU when available.

---

## 2. Pipeline

Every stage except the last works per camera and is cached (Section 5).

### 2.1 Detection (`detect.py`)
Every frame of the camera's video (or of the `--frames` range) is decoded in order and passed to the detector in batches of consecutive frames. Output per camera: rows (frame, x, y, w, h, score, class), with the box's top-left corner and size in pixels.

A video that cannot be opened, or whose decoding stops early, fails the build instead of producing a partial result that would be cached. Detection must decode up to the last frame of the requested range, or of the video: the frame count of the video header, or the count in `cam_framenum/<scenario>.txt` if that is smaller. All 65 videos of the six scenarios decode exactly their header count; `cam_framenum/S06.txt` lists 2,000 frames for the S06 videos, which decode 2,001. The frames that the dataset's ReadMe describes as skipped or stuck do not shorten the decoded stream. The crop extraction likewise fails if decoding stops before the last frame it needs.

| Detector | Model | Settings (defaults) |
|---|---|---|
| `yolo26x` | YOLO26x (COCO), ultralytics | input 640, score > 0.1, COCO classes car / bus / truck (2, 5, 7), fp16, batch 8 frames |
| `rtdetrv2_r50` | RT-DETRv2-R50 (COCO), Hugging Face `PekingU/rtdetr_v2_r50vd` at revision `282494075698cab9faa1096ae26856890030c817` | the model's image processor (resize to 640 × 640, scale to [0, 1]), score > 0.1, labels car / bus / truck selected through `id2label`, at most one label per query, fp16, batch 8 frames; boxes clipped to the frame |

RT-DETRv2 scores every query against every class, and the post-processing of transformers keeps the highest-scoring (query, class) pairs, so one query can yield the same box twice, for example as car and as truck. The detector reproduces that selection with the query index kept (sigmoid scores, top-k over the flattened query × class scores with k = number of queries, label = index mod classes, query = index div classes, boxes converted and scaled as in transformers), applies the score threshold and the label filter, and keeps only the highest-scoring vehicle label of each query; the result is the library's output minus these duplicates (Section 6.3). Overlapping boxes from different queries remain at this score threshold; the class-agnostic NMS before tracking (Section 2.2, on by default) removes them.

### 2.2 Tracking (`track.py`)
- **NMS:** class-agnostic greedy NMS per frame; a box is dropped when its IoU with a higher-scoring box exceeds `nms.iou`. On by default at IoU 0.40 (`nms.enabled = false` turns it off).
- **Trackers:** the trackers built into ultralytics 8.4.199, by name: `bytetrack`, `botsort` (default), `fasttrack`, `tracktrack`. Each is created from its ultralytics YAML file with optional overrides (for example `track_buffer`).
- **Default combination:** YOLO26x, NMS at IoU 0.40 (the value selected on S02 by `experiments/detector_comparison`) and BoT-SORT were chosen by `experiments/detector_tracker_search`, which built the S02 index of 16 detector × NMS × tracker combinations and compared their photo-search accuracy; the earlier default, YOLO26x + ByteTrack without extra NMS, is the configuration verified against `experiments/crop_selection` in Section 6.1.
- A new tracker is created for every camera, so track ids start at 1 in every camera. Every frame of the range is passed to the tracker, including frames without detections.
- The tracker receives the cached boxes with `img=None`. The cameras are static, so no global motion compensation is applied (BoT-SORT's and TrackTrack's `gmc_method` has no effect), and no appearance features are used (`with_reid = true` is rejected). TrackTrack's recovery of boxes suppressed by the detector's NMS needs the detector's raw outputs and is therefore not available on cached boxes.
- Output per camera: rows (frame, track id, x, y, w, h, score, class). The boxes are the tracker's Kalman-filtered boxes.

### 2.3 Tracklet filter (`tracklets.py`)
A track is kept as a tracklet when all three rules hold:

| Rule | Setting (default) |
|---|---|
| At least `min_frames` frames | `min_frames = 10` |
| At least `min_roi_share` of its bottom-centre points inside the camera's `roi.jpg` | `min_roi_share = 0.5` |
| Not static: the diagonal of the bounding box of its box centres is at least `min_move` × its median box height | `min_move = 0.75` |

### 2.4 Candidate crops and thumbnail (`crops.py`)
- **Candidates:** up to `candidates` (30) frames per tracklet, evenly spaced over its frames (all frames if it has fewer).
- **Thumbnail:** the crop of the tracklet's largest box over all its frames; it is shown with a search result and is not embedded.
- **Crop:** the box with a margin of `margin` (5 %) of the box width and height on each side, clipped to the frame, skipped if a side is below 8 px, downscaled with area interpolation to a longest side of at most `max_side` (512 px), stored as JPEG (quality 92). `max_side` should not be below the embedder's input size (256 or 384 px); the build warns otherwise.

### 2.5 Embedding (`embedders.py`)
All candidate crops are embedded, so that a change of the selection or aggregation (Section 2.6) needs no new embedding.

| Embedder | Model | Input | Output |
|---|---|---|---|
| `siglip2_b_256` (default) | `google/siglip2-base-patch16-256` at revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`, generic image tower without Re-ID training | 256 × 256 | 768-d |
| `finetuned` | Image tower fine-tuned from `google/siglip2-base-patch16-384`, loaded from a checkpoint file (`checkpoint = "<path>.pt"`) | 384 × 384 | 768-d |

- **Preprocessing (both):** RGB, bicubic resize to the square input size (PIL), scaling to [0, 1], mean and standard deviation 0.5. Bicubic is deliberate although the models' preprocessor configurations specify bilinear: the fine-tuned checkpoint was trained and evaluated with bicubic resizing, as were the experiments of `experiments/crop_selection`, and its reference embeddings are reproduced only this way. The embedding is the L2-normalised pooled output of the image tower. fp16 on CUDA, fp32 on the CPU; batch 64.
- **Checkpoint format (`finetuned`):** the file written by `experiments/matching_postprocessing/train.py`, a `torch.save` file holding `dict(base="siglip2_b_384", revision=<Hugging Face revision of the base>, state_dict=..., epoch=..., val_mAP=...)`. The model is built from the configuration of the base at that revision and the `state_dict` is loaded with strict key matching: keys `m.*` are the SigLIP2 model, keys `blocks.*` are its vision encoder layers (the same tensors under a second name). The file's SHA-256, base, revision, epoch and validation mAP are recorded in the manifest.
- **Query photos:** `Embedder.embed(images)` accepts PIL images or H × W × 3 uint8 numpy arrays in RGB order and applies the same preprocessing as for the gallery crops. `embedders.load_for_index(manifest)` builds the embedder of an index and checks it against the manifest: name, repository and revision, and for `finetuned` also the base and the checkpoint's SHA-256 (the file name may differ). For `finetuned`, pass `checkpoint=<path>`; this path is taken as given, i.e. absolute or relative to the working directory.

### 2.6 Selection and aggregation
For each tracklet, `k` (10) of its candidate crops are selected and their embeddings combined into the sighting embedding:

| Setting | Values (default first) |
|---|---|
| `selection.method` | `largest`: the k largest boxes (ties in frame order); `uniform`: k evenly spaced candidates (k = 1: the middle one) |
| `selection.aggregation` | `area`: mean weighted by box area; `mean`: plain mean. Both are L2-normalised. |

The default, the 10 largest boxes with an area-weighted mean, is the setting recommended by `experiments/crop_selection`. A tracklet without any valid candidate crop (every candidate crop has a side below 8 px) has no embedding and is left out of the index; the manifest counts such tracklets.

### 2.7 GT labels (`gt.py`, evaluation only)
With `--gt-labels`, each tracklet is labelled with the GT vehicle it follows: per frame, tracklet boxes and GT boxes are matched (Hungarian algorithm on IoU); the tracklet takes the most frequent GT id among matches with IoU ≥ 0.3, kept if it covers at least max(3, 50 %) of the tracklet's frames within that vehicle's annotated span, and −1 otherwise. The threshold is low because the GT boxes are drawn with a margin (about twice the area of a tight box). The GT annotates only vehicles seen by two or more cameras, so −1 also marks real vehicles seen by one camera only.

---

## 3. Configuration

A build is defined by a TOML file; `configs/default.toml` states the defaults. Settings left out take the code defaults. Unknown sections and keys, sections that are not tables, and values of the wrong type or out of range are rejected with a message naming the key: `selection.k`, `crops.candidates`, `crops.max_side`, `filter.min_frames` and `run.workers` are integers, `crops.margin`, `filter.min_roi_share`, `filter.min_move` and `nms.iou` finite numbers, `nms.enabled` a boolean, and the `[paths]` entries and `tracker.name` strings; `[matching]` must name a known matching method with exactly its parameters, and `matching.threshold` must be a number in [0, 1] (the range of the demo's threshold; the scores of both methods lie in [−1, 1]) or be left out (no cut). A layer of the configuration (the TOML file, then the overrides of `load_config()`) that sets `matching.method` also sets its parameters: the `matching.params` of earlier layers are dropped, so that a method can be switched by an override. Relative paths in a configuration file (`[paths]`, the YOLO26x `weights`, the `finetuned` `checkpoint`) are resolved against the `vehicle_search` directory; the `checkpoint` argument of `embedders.load_for_index()` is not (Section 2.5).

| Section | Keys (default) |
|---|---|
| `[paths]` | `dataset` (`../dataset/AICity22_Track1_MTMC_Tracking`), `cache` (`cache`) |
| `[detector]` | `name` (`yolo26x`) and the settings of that detector (below) |
| `[nms]` | `enabled` (`true`), `iou` (0.4) |
| `[tracker]` | `name` (`botsort`); `[tracker.overrides]`: any key of the tracker's ultralytics YAML |
| `[filter]` | `min_frames` (10), `min_roi_share` (0.5), `min_move` (0.75) |
| `[crops]` | `candidates` (30), `margin` (0.05), `max_side` (512) |
| `[selection]` | `method` (`largest`), `k` (10), `aggregation` (`area`) |
| `[embedder]` | `name` (`siglip2_b_256`) and the settings of that embedder (below) |
| `[matching]` | `method` (`cosine`), `threshold` (left out: no cut); `[matching.params]`: the parameters of the method (none for `cosine`). Written into the manifest (Section 4.2); they do not enter any cache key, so changing them rebuilds an index from the cached stages in seconds |
| `[run]` | `workers` (8): processes for the crop extraction; does not affect the result |

| Component | Settings (defaults) |
|---|---|
| `yolo26x` | `weights` (`weights/yolo26x.pt`), `imgsz` (640), `score` (0.1), `classes` ([2, 5, 7]), `fp16` (true), `batch` (8), `device` (`auto`) |
| `rtdetrv2_r50` | `repo` (`PekingU/rtdetr_v2_r50vd`), `revision` (`282494075698cab9faa1096ae26856890030c817`), `score` (0.1), `labels` (["car", "bus", "truck"]), `fp16` (true), `batch` (8), `device` (`auto`) |
| `siglip2_b_256` | `repo` (`google/siglip2-base-patch16-256`), `revision` (`3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`), `fp16` (true), `batch` (64), `device` (`auto`) |
| `finetuned` | `checkpoint` (required), `fp16` (true), `batch` (64), `device` (`auto`) |

`device = "auto"` selects CUDA when available and the CPU otherwise; `fp16` applies on CUDA only.

---

## 4. Index format (version 1)

An index is a directory. It is a build output and is not committed (`*.npy`, `*.npz` and `**/cache/` are ignored by git); the default location is `vehicle_search/cache/indexes/<name>/`.

```
<index>/
  manifest.json
  sightings.json
  embeddings.npy
  boxes.npz
  thumbs/<sighting_id>.jpg
  gt_labels.json            (optional, evaluation only)
  groups.json               (optional, with the manifest entry linking; Section 4.7)
```

### 4.1 Sightings and synchronized time
- **Sighting key:** a sighting is identified by (scenario, camera, track id). Camera names are not unique across scenarios: c010 appears in S03 and S05, and c016 to c036 are the same cameras in S04 and S05 at different times. Track ids are unique within one camera of one scenario.
- **Sighting id:** `<scenario>_<camera>_<track id, 6 digits>`, for example `S05_c010_000123`; only letters, digits, `_` and `-`. It is stable for a given build configuration and changes when the detector, the NMS or the tracker changes.
- **Synchronized time:** seconds within the scenario, `time = offset + (frame − 1) / fps`, where `frame` is the 1-based frame number (as in the GT files), `offset` is the camera's entry in `cam_timestamp/<scenario>.txt` (the start time of its video in seconds, according to the dataset's ReadMe) and `fps` is read from the video file (10 for all cameras except S03 c015 with 8). Values are rounded to milliseconds. **Times are comparable only within one scenario.** The dataset's ReadMe notes that some videos skip or repeat frames because of transmission noise, so cameras are not perfectly aligned.

### 4.2 `manifest.json`

| Field | Content |
|---|---|
| `format_version` | `1` |
| `name` | Name of the index directory |
| `created_utc` | Creation time, ISO 8601 in UTC (`2026-12-01T12:00:00Z`) |
| `scenarios` | List of scenarios |
| `cameras` | One object per camera: `scenario`, `camera`, `frame_count` (from the video header), `frame_range` ([first, last] frame processed), `fps`, `time_offset` (s), `width`, `height`, `tracks` (tracks from the tracker), `tracklets` (after the filter), `sightings` |
| `counts` | `cameras`, `tracks`, `tracklets`, `tracklets_without_crops`, `sightings` (= N), `boxes` (= M) |
| `config` | Complete resolved configuration of every stage: `detector`, `nms`, `tracker` (name, overrides and the full parameter set), `filter`, `crops`, `selection`, `embedder`, including the resolved device and precision and the library versions |
| `models` | Provenance. `detector`: `name` and either `weights` (file name) + `sha256` (YOLO26x) or `repo` + `revision` (RT-DETRv2). `embedder`: `name`, `repo`, `revision`; for `finetuned` also `base`, `checkpoint` (file name), `checkpoint_sha256`, `epoch`, `val_mAP` |
| `embedding_dim` | D |
| `matching` | `{"method": <name>, "params": {...}}` from the `[matching]` section of the build configuration; the methods and their parameters are listed in `index.MATCHING_PARAMS` (Section 7.4). `{"method": "cosine", "params": {}}`: score = dot product of the L2-normalised query and sighting embeddings. `{"method": "xcam_dba", "params": {"k": <int ≥ 1>, "alpha": <number > 0>}}`: cosine similarity with the sighting embeddings after cross-camera DBA, which is computed from `embeddings.npy` when the index is loaded (no further file). A reader that does not know the method rejects the index |
| `threshold` | Score below which the demo reports "Not found", from `matching.threshold` of the build configuration; `null` when it is not set (no cut). The value belongs to the embedder and the matching method: `experiments/matching_threshold` chose it for the fine-tuned embedder. Readers accept `null`. |
| `code` | `git_commit` of the checkout and `git_dirty` (uncommitted changes under `vehicle_search/`); both `null` outside git. Cached stages may have been computed by earlier code than the recorded commit: a cache entry is recomputed only when its key changes, which for a change of the code requires the stage's `VERSION` to be bumped (Section 5) |
| `cache_keys` | Key of each cached stage the index was built from (Section 5) |
| `linking` | Optional: the linking stored in the index (Section 4.7). Absent in an index as built |

### 4.3 `sightings.json`
A JSON list with one object per sighting, in the row order of `embeddings.npy`: by scenario (in the order given to the build), then camera and track id.

| Field | Type | Content |
|---|---|---|
| `sighting_id` | string | Section 4.1 |
| `scenario`, `camera` | string | For example `S05`, `c010` |
| `track_id` | int | Track id within the camera |
| `first_frame`, `last_frame` | int | 1-based frame numbers of the first and last box |
| `num_detections` | int | Number of boxes (frames) of the tracklet |
| `start_time`, `end_time` | float | Synchronized time of the first and last frame (s) |
| `embedding_frames` | list of int | Frames whose crops went into the embedding, increasing |
| `thumbnail` | string | Path of the thumbnail relative to the index directory; always exactly `thumbs/<sighting_id>.jpg` |

### 4.4 Arrays and images
- **`embeddings.npy`:** float32 `[N, D]`, L2-normalised; row i belongs to sighting i.
- **`boxes.npz`:** `rows` float32 `[M, 6]` = (frame, x, y, w, h, score) and `offsets` int64 `[N + 1]`; sighting i owns `rows[offsets[i]:offsets[i + 1]]`, sorted by frame. Boxes are the tracker's boxes in pixels (top-left corner and size), for drawing.
- **`thumbs/<sighting_id>.jpg`:** crop of the sighting's largest box, with the crop settings of Section 2.4.

### 4.5 `gt_labels.json` (evaluation only)
Written only with `--gt-labels` and never read by the demo: `{"rule": <text of the labelling rule>, "iou_thr": 0.3, "labels": {<sighting_id>: <GT vehicle id or −1>}}`. GT vehicle ids are unique within a scenario only.

### 4.6 Loading and validation
`load_index(path, linking=True)` returns an `Index` with `manifest`, `sightings`, `embeddings`, `box_rows`, `box_offsets`, `groups` (the group id of each row, int64 [N], or `None` for an index without a linking, Section 4.7), `boxes(i)` and `thumbnail(i)`. It raises `IndexFormatError` with the path and the reason when a file cannot be parsed, a file or manifest field is missing or has the wrong type (`matching`, `counts`, `embedding_dim`, `config` and `models`, which must hold an `embedder` object, the lists `scenarios` and `cameras`, the fields of each sighting record), the format version is not 1, the matching method is unknown or its parameters are not exactly those of the method, the threshold is neither `null` nor a finite number (booleans are rejected), the counts of sightings, embedding rows and box offsets disagree, the embedding dimension differs from `embedding_dim`, an embedding is not finite or not unit-length (tolerance 1e-3), the box offsets are inconsistent (they are compared as signed integers), a sighting id is duplicated or contains other characters than letters, digits, `_` and `-`, a thumbnail path is not `thumbs/<sighting_id>.jpg`, a sighting's `num_detections` differs from its number of box rows, or a thumbnail is missing. The checks of an index with a linking are listed in Section 4.7; `linking=False` skips them and leaves `groups` at `None`.

```python
import numpy as np
from vehicle_search.embedders import load_for_index
from vehicle_search.index import load_index

idx = load_index("cache/indexes/s05_default")
emb = load_for_index(idx.manifest)            # finetuned: load_for_index(idx.manifest, checkpoint="<path>.pt")
q = emb.embed([photo])[0]                     # PIL image or RGB uint8 array
scores = idx.embeddings @ q                   # cosine similarity
for i in np.argsort(-scores)[:10]:
    s = idx.sightings[i]
    print(s["camera"], s["start_time"], s["end_time"], scores[i], idx.thumbnail(i), idx.boxes(i)[:1])
```

### 4.7 Linking (optional)
A linking assigns every sighting to a **group**, a set of sightings of one scenario that is taken to be one vehicle (Section 8). It is an addition to an existing index, written by `python -m vehicle_search.link` or `link.write_linking()` without rebuilding the index, and consists of two parts:

- **Manifest entry `linking`:** `method` (`components`, `average` or `mutual_knn`), `params` (`threshold`, and `k` for `mutual_knn`), `similarity` (`"cosine"`: dot product of the sighting embeddings), `gate` (`{"name": "none" | "max_gap" | "range", "params": {...}}`, for `max_gap` `{"seconds": <number>}`, for `range` `{"table": {"window_seconds", "margin_seconds", "margin_fraction", "ranges"}, "directed": <bool>}`, Section 8.5), `group_score` (`max`, `mean` or `top3_mean`: the default ranking of suggestions, Section 8.3), `groups` (number of groups G) and `created_utc`.
- **`groups.json`:** `{"linking": <the same object as the manifest entry>, "groups": {<sighting_id>: <group id>}}`, with group ids 0 … G − 1, numbered in the row order of the first sighting of each group.

The manifest entry makes the addition visible: an index without it is a valid index without a linking (`Index.groups` is `None`), and a `groups.json` next to such a manifest is ignored. `write_linking()` writes `groups.json` first and the manifest second, and `remove_linking()` (`--remove`) the other way round, so an interrupted write leaves either the previous state or a `groups.json` that `load_index()` rejects as not belonging to the manifest entry. Such an index, or one whose `groups.json` was lost, no longer loads with its linking, but it can always be repaired: `write_linking()`, `remove_linking()` and the command line read the index with `load_index(path, linking=False)`, so a new linking or `--remove` replaces the broken one. A rebuild of the index (`write_index()`) replaces the directory and drops the linking, since sighting ids change with the build configuration.

When the manifest has a `linking` entry, `load_index()` also raises `IndexFormatError` when a field of the entry is missing, the method, gate or group score is unknown, the parameters are invalid for the method or gate (for example a `k` for `components`, a negative `seconds`), `groups.json` is missing, cannot be parsed, or holds another `linking` object than the manifest, its groups do not cover exactly the sighting ids, a group id is not an integer, the ids are not 0 … G − 1 without gaps, G differs from the entry's `groups`, a group holds sightings of two scenarios, or a group holds two sightings of one camera whose frame ranges overlap (the constraint of Section 8.1).

---

## 5. Stage caches

Each stage writes one file per camera to `cache/<stage>/<key>/<scenario>_<camera>.npz`, with a `config.json` that records what the key stands for. The key is a hash of the stage's resolved configuration, the version of its code and the key of its input, so a change in one stage leads to new keys for that stage and the stages after it, while all earlier stages are read from the cache. The code version is a `VERSION` constant in the stage's module (`detect.py`, `track.py`, `tracklets.py`, `crops.py`, `embedders.py`), to be increased whenever the logic of that stage changes; otherwise a build keeps reusing results of the earlier code. The selection, the aggregation and the index itself are computed from the cached embeddings in seconds and are not cached.

| Stage | Key covers | File content |
|---|---|---|
| `detections` | detector settings (weights SHA-256 or repo + revision, input, score, classes, precision, batch, device, library version), the frame range, the real path of the dataset root, `detect.VERSION` | `rows` float32 [n, 7] = (frame, x, y, w, h, score, class); `frame_range` |
| `tracks` | NMS settings, tracker name, overrides and full parameters, ultralytics version, `track.VERSION`; detections key | `rows` float64 [n, 8] = (frame, track id, x, y, w, h, score, class) |
| `tracklets` | filter settings, `tracklets.VERSION`; tracks key | `rows` of the kept tracklets; `tracks` (number of tracks before the filter) |
| `crops` | crop settings, the minimum side (8 px) and JPEG quality (92), `crops.VERSION`; tracklets key | per crop: `tid`, `kind` (0 candidate, 1 thumbnail), `frame`, `box`; JPEG bytes in `jpeg` with `offsets` |
| `embeddings` | embedder settings (repo + revision or checkpoint SHA-256, precision, batch, device, library version), `embedders.VERSION`; crops key | `emb` float32 [candidates, D], in the order of the candidate crops |

- Detections depend only on the detector, so all trackers and NMS settings of a detector replay the same cached boxes.
- `batch` and `device` are part of the detection and embedding keys on purpose: results on the GPU can differ slightly with the batch size and between devices, so a changed batch size or device recomputes the stage instead of mixing results.
- Files are written to a temporary file and renamed, so an interrupted build leaves no partial cache entry; the index directory is written in the same way.
- The dataset is identified by the resolved real path of its root (`os.path.realpath`, so a symbolic link to the same copy gives the same key), and its videos by scenario and camera. A configuration pointing at another copy of the dataset therefore recomputes every stage; a change of the files of the same copy is not detected, so after such a change the cache directory should be deleted. The cache is never cleaned automatically.
- The crop extraction decodes the videos a second time; it runs one process per camera (`run.workers`).

---

## 6. Verification

Run on an NVIDIA GeForce RTX 5090 Laptop GPU (24 GB) with an AMD Ryzen AI 9 HX 370 (24 threads) under WSL2, with the library versions of `uv.lock` (the same torch, ultralytics, transformers, OpenCV and NumPy versions as `experiments/crop_selection`).

### 6.1 Equivalence with `experiments/crop_selection`
S05 (19 cameras, every frame) was indexed with the earlier default configuration, YOLO26x + ByteTrack without extra NMS (`nms.enabled = false`, `tracker.name = "bytetrack"`), with the default tracklet filter and `--gt-labels`, and compared with `experiments/crop_selection/results/yolo_tracklets_S05.json` and its cached tracklets. The YOLO26x weights file is the same (SHA-256 `9fdd44a3…7003e92`).

| Count (S05 total) | `vehicle_search` | `crop_selection` |
|---|---:|---:|
| Tracks from ByteTrack | 8,755 | 8,755 |
| Tracklets after the filter | 2,652 | 2,652 |
| Tracklets with a GT label | 1,775 | 1,775 |
| GT tracklets covered | 1,632 of 1,779 | 1,632 of 1,779 |
| Candidate crops | 74,487 | 74,487 |

- All five counts agree for each of the 19 cameras, the tracklet rows (frame, track id, box, score, class) are bit-identical in every camera, and the GT labels of all 2,652 tracklets are identical. Every tracklet has at least one candidate crop, so the index holds 2,652 sightings.
- **Photo search:** with the crop settings of `crop_selection` (5 % margin, longest side 320 px, 30 candidates, the 10 largest, area-weighted) and `siglip2_b_256`, the photo-search mAP on S05 (protocol of `crop_selection`, Sections 2.4 and 7.1 of its README: 1,776 GT query crops, gallery = sightings of the other cameras) is 0.37332, equal to the value stored in `results/eval_crops_yolo.json` for this setting (0.37332). The query embeddings computed by this package agree with the stored ones to a cosine similarity of at least 0.999997.

### 6.2 Build time (S05)
Wall time per stage of the S05 build of Section 6.1 (default crop settings, 73,845 frames), including model loading:

| Stage | Wall time (s) | Throughput |
|---|---:|---|
| Detection (YOLO26x, fp16, batch 8) | 834.5 | 88 frames/s, decoding included |
| Tracking (ByteTrack) | 49.6 | 0.7 ms per frame |
| Tracklet filter | 0.9 | |
| Candidate crops and thumbnails (8 processes) | 90.2 | each video decoded once more |
| Embedding (SigLIP2-B/16-256, fp16, batch 64) | 187.1 | 398 crops/s, JPEG decoding and preprocessing included |
| Selection, aggregation, GT labels, index | 2.7 | |
| **Total** | **1,166.6** | |

Wall times depend on the load of the machine: a second build from scratch of the same configuration, run while other jobs used the CPU, took 1,416.1 s (detection 1,017.2 s). Rebuilding with only the crop settings changed (longest side 320 px) read the detections, tracks and tracklets of all 19 cameras from the cache and took 272.6 s (crops 91.2 s, embedding 177.4 s, index 2.5 s). The S05 index takes 95 MB on disk, mostly thumbnails; the stage caches of one S05 build take about 1.2 GB, of which 0.9 GB are the candidate crops.

### 6.3 Note on RT-DETRv2 at score 0.1
On S02 c006 (frames 1 to 300), the post-processing of transformers returns 148 vehicle boxes per frame for RT-DETRv2 at score > 0.1. Keeping one label per query (Section 2.1) removes 30 % of them, all of which repeat the box of a kept row of the same query, and leaves 104 boxes per frame (42 at score ≥ 0.25); every kept row equals a row of the library's output. YOLO26x returns 25 boxes per frame (17 at score ≥ 0.25). With ByteTrack, the de-duplicated RT-DETRv2 boxes give 206 tracks and 111 tracklets, against 82 tracks and 51 tracklets for YOLO26x. Class-agnostic NMS also removes overlapping boxes from different queries: 61 boxes per frame remain at IoU 0.40 and 85 at IoU 0.7.

---

## 7. Search (`search.py`)

`search.py` answers a query over one index: the photo is embedded with the embedder that built the index, scored against every sighting with the matching method of the manifest, filtered, cut at the threshold and ranked. The matching method and "Not found" threshold experiments call the same `score()` and `search_embedding()`, so that what they measure is what the demo does.

```python
from PIL import Image
from vehicle_search.search import Searcher, sighting_frames

s = Searcher("cache/indexes/s05_default")                 # finetuned index: Searcher(path, checkpoint="<path>.pt")
res = s.search(Image.open("photo.jpg"), top_k=10)         # or an H x W x 3 uint8 RGB array
if not res.found:
    print("Not found")
for h in res.hits:
    print(h.rank, round(h.score, 3), h.scenario, h.camera, h.start_time, h.end_time, h.thumbnail)
frames = sighting_frames(s.index, res.hits[0].row, n=3)   # supporting frames with the sighting's box drawn
```

### 7.1 API

| Function | Content |
|---|---|
| `Searcher(index_path, checkpoint=None, device="auto")` | Loads the index with `load_index()` and the embedder with `embedders.load_for_index()`, which checks the model against the manifest (Section 2.5). `checkpoint` is required for an index built with `finetuned`. Attributes `index`, `embedder` and `threshold` (the manifest value) |
| `Searcher.search(image, top_k=10, threshold="manifest", scenario=None, cameras=None, exclude_cameras=None)` | Embeds the photo and returns `search_embedding()` of its embedding |
| `Searcher.embed(image)` | The query embedding [D] of a photo |
| `Searcher.search_embedding(vector, ...)`, `search_embedding(index, vector, ..., scores=None)` | The same ranking for an embedding already computed (for example the embedding of a sighting, or of a photo searched before). The module-level function needs no model and does not import torch; it also accepts the query's scores (below) |
| `score(query_embeddings, index)` | Scores [q, N] (float32) of q query embeddings ([q, D], or one [D]) against all N sightings, with `manifest["matching"]` |
| `sighting_frames(index, row, n=3, dataset_root=None, box_color=(255, 0, 0), frames=None)` | Supporting frames of a sighting (Section 7.5) |

- **Photo:** a PIL image (its EXIF orientation is applied) or an H × W × 3 uint8 array in RGB order, of any size. It receives the preprocessing of the gallery crops (Section 2.5): it is resized to the square input of the model without keeping its aspect ratio, and no detector runs on it. A photo should therefore show one vehicle, cropped closely like the thumbnails. Other inputs (grey-level or four-channel arrays, other dtypes, empty images, file names) raise `ValueError`.
- **`top_k`:** number of hits, a positive integer, or `None` for all hits.
- **`scenario`:** only the sightings of this scenario of the index.
- **`cameras`, `exclude_cameras`:** camera names (a string or a list) to keep or to leave out. A name applies in every scenario of the index (c010 of S03 and of S05 are the same camera at different times); `scenario` restricts it to one. An empty list for `cameras` keeps no camera. Unknown scenario or camera names raise `ValueError`.
- **Ranking:** descending score; equal scores keep the row order of the index, so a search is deterministic.
- **`scores`** (keyword-only, module-level `search_embedding` only): the scores of `vector` against every sighting as returned by `score()` ([N] or [1, N]). The ranking then uses them instead of scoring the query again, so that a caller that needs several rankings of one query, or a ranking and its suggestions (`suggest()` takes the same scores, Section 8.3), scores it once; the demo does so for every ranking. They must be N finite numbers (otherwise `ValueError`, as in `suggest()`), and they are used as given, so they must be the scores of `vector`; the vector is still checked, and `SearchResult.query` is the vector. With the scores of `vector` the result is the same as without them; `None` (the default) computes them.

### 7.2 Result

`SearchResult`:

| Field | Content |
|---|---|
| `found` | `True` when at least one hit remains; `False` is "Not found" |
| `hits` | List of `Hit`, best first |
| `threshold` | The threshold that was applied, or `None` (no cut) |
| `searched` | Number of sightings searched, after the scenario and camera filters |
| `matches` | Number of searched sightings at or above the threshold (all searched sightings without a threshold); may exceed `len(hits)` when `top_k` is smaller |
| `query` | The query embedding [D] (float32), so that a change of the filters or the threshold needs no new embedding |

`to_dict()` gives the JSON-serialisable form without `query`. `Hit` holds `rank` (from 1), `score`, `row` (row of the sighting in `sightings.json`, `embeddings.npy` and `boxes.npz`), the fields `sighting_id`, `scenario`, `camera`, `track_id`, `start_time`, `end_time` (synchronized time, s), `first_frame`, `last_frame` and `num_detections` of the sighting record (Section 4.3), and `thumbnail`, the absolute path of the thumbnail.

### 7.3 Threshold and "Not found"

| `threshold` argument | Applied threshold |
|---|---|
| `"manifest"` (default) | `manifest["threshold"]`; `null` means no cut |
| a finite number | this number, whatever the manifest holds |
| `None` | no cut, whatever the manifest holds |

Without a cut, a search returns its top-k hits and `found` is `True` whenever the filters leave at least one sighting. With a threshold, hits with a score below it are dropped (a score equal to it is kept; the float32 score is compared with the threshold in double precision); if none remains, the result is "Not found": `found` is `False` and `hits` is empty. The manifest's threshold comes from the build configuration (`matching.threshold`, Section 3) and is `null` when the configuration leaves it out; an index built with `null` reports "Not found" only when a threshold is passed explicitly.

### 7.4 Scoring

`score()` dispatches on `manifest["matching"]["method"]` through the mapping `MATCHING` (name → function `fn(Q, index, **params)` returning the [q, N] scores, with `params` from `manifest["matching"]["params"]`). Two methods are available:

| Method | Score |
|---|---|
| `cosine` | Dot product of the L2-normalised query and the sighting embeddings (unit length in the index); scores lie in [−1, 1] |
| `xcam_dba` (`k`, `alpha`) | Cross-camera database-side augmentation: every sighting embedding is replaced by the L2-normalised sum of itself and its `k` most similar sightings of the other cameras of its scenario, each weighted by max(cosine, 0)^`alpha` with `alpha` > 0 (at 0 a neighbour of negative cosine would get the weight 0⁰ = 1; fewer than `k` such sightings: all of them; equal similarities: the lower row first); the score is the cosine similarity of the query with the augmented sightings, in [−1, 1]. The augmented gallery depends on the whole index and on no query; it is computed in double precision, one scenario at a time, once per loaded index (`Index.derived`; `Searcher` computes it when it loads the index: 0.5 s for the 2,448 sightings of S05) and the query part adds about 0.3 ms. Chosen on S02 by `experiments/matching_threshold` with `k` = 3, `alpha` = 3 |

The scores are float32 for both methods. A new method is added as one function in `MATCHING` and its name with the names of its parameters in `index.MATCHING_PARAMS`, which `load_index()` and the configuration check accept; a test checks that both lists agree. Query embeddings must have the index's dimension and be finite; a zero vector has no cosine similarity and raises `ValueError`.

The product is computed with `np.einsum` on a C-contiguous float32 copy of the queries rather than with a BLAS matrix product, for two reasons measured on S05:

- **Same scores alone and in a batch.** The scores of a query are bit-identical whether it is scored alone, as in the demo, or within a batch of any size and memory layout, as in the experiments. A BLAS product differs between the two in the last bit of float32 (up to 9 × 10⁻⁸), which reorders sightings whose scores are that close: with a BLAS product, scoring the same query embeddings of `s05_default` one by one and as one batch changed the average precision of 6 of the 1,779 queries of Section 7.7 (by at most 0.0006).
- **No BLAS threads for one query.** NumPy's OpenBLAS runs a product of this size on all CPU threads. When the CPU is busy, for example with the threads of the embedding model, one product took 4 to 11 ms instead of 0.08 ms; `np.einsum` is single-threaded and takes about 0.3 ms.

Scoring a batch of 1,779 queries takes about 0.45 s, against 17 to 52 ms with BLAS, which is negligible for the experiments. The search is exact: every sighting is scored and the scores are fully sorted. An S05 index holds 2,652 sightings of 768 dimensions (8 MB), and the search part of a query takes about 1 ms (Section 7.7), so an approximate nearest-neighbour index would add a dependency and approximation errors without a measurable gain in response time.

### 7.5 Supporting frames

`sighting_frames(index, row, n=3, dataset_root=None, box_color=(255, 0, 0), frames=None)` returns `n` frames of the sighting, evenly spaced over its frames (all of them if it has fewer, the same rule as the candidate crops, Section 2.4), or, with `frames`, the given 1-based frame numbers of the sighting (for example frames of its `embedding_frames`; each must be a frame of the sighting, the result is in time order without repetitions), decoded from its video, each as a `SightingFrame` with `frame` (1-based number), `time` (synchronized time, s), `box` (x, y, w, h of the sighting's box in that frame, from `boxes.npz`) and `image`, the full frame as an H × W × 3 uint8 RGB array with the box drawn in `box_color` (RGB, red by default; `None` leaves the frame without the box, for a caller that draws it itself). `dataset_root` defaults to the repository's dataset (Section 1). A missing video raises `FileNotFoundError` naming the path, a video whose frame size differs from the manifest raises `ValueError` (wrong dataset), and a video that ends before a requested frame raises `RuntimeError`. Gaps of up to 15 frames between requested frames are decoded through, longer ones are skipped by seeking; on 40 S05 sightings the decoded frames were identical to sequential decoding, which the crop extraction uses. One call with n = 3 takes about 0.3 s (median over the same 40 sightings, 0.25 to 0.35 s in two runs), mostly video decoding.

### 7.6 Command line

```bash
uv run python -m vehicle_search.search --index cache/indexes/s05_default --image photo.jpg --top-k 10
uv run python -m vehicle_search.search --index cache/indexes/s05_finetuned --checkpoint <path>.pt --image photo.jpg --threshold 0.5 --exclude-cameras c010
```

| Option | Meaning |
|---|---|
| `--index`, `--image` | Index directory and query photo (any format PIL reads) |
| `--top-k` | Number of hits (default 10) or `all` |
| `--threshold` | A number, `none` (no cut) or `manifest` (default) |
| `--checkpoint` | Checkpoint of the `finetuned` embedder |
| `--device` | `auto` (default), `cuda` or `cpu` |
| `--scenario`, `--cameras`, `--exclude-cameras` | Filters of Section 7.1 |

The output is the JSON form of the result (Section 7.2) with the index and photo paths; scores are rounded to six decimals.

### 7.7 Verification

Run on the machine of Section 6 with two S05 indexes of the configuration of Section 6.1 (YOLO26x + ByteTrack without extra NMS), both built with `--gt-labels`: `s05_default` (`siglip2_b_256`, the index of Section 6.1) and `s05_finetuned` (`finetuned` with the fine-tuned SigLIP2-B 384 checkpoint chosen as the Re-ID model of the system). The second build read the detections, tracks, tracklets and crops of the first from the cache and computed only the embeddings (557 s), so both indexes hold the same 2,652 sightings.

**Unit tests.** `tests/test_search.py` (42 tests, CPU, without torch) uses a synthetic index of six sightings in two scenarios and a stand-in embedder: ranking order and equal scores, top-k, scenario and camera filters, the threshold cases (manifest `null`, manifest number, explicit number, explicit `None`, a score equal to the threshold, "Not found"), `search_embedding`, a search with precomputed scores equal to the search without them (under several filters and thresholds, scores [N] or [1, N]), the given scores used without scoring again, bad scores and the vector still checked, equality of the hit scores with `score()`, dispatch on the matching method, batch independence of the scores, bad inputs, the command line, and `sighting_frames` on a synthetic video (frame numbers, given frames, synchronized times, box position and colour, the seek path, missing video, wrong frame size); for `xcam_dba`, agreement of the augmented gallery with the implementation of `experiments/matching_postprocessing`, neighbours restricted to the other cameras of the scenario (and the case without any), batch independence, computation once per loaded index, an index loaded by `Searcher`, and the refusal of a non-positive `alpha`. `tests/test_index.py` and `tests/test_cache.py` check the validation of the method's parameters in an index and in a build configuration.

**Consistency.** Every sighting of an index was used as a query, once with its own embedding (`search_embedding`) and once with its thumbnail as the photo (`Searcher.search`):

| Index | Own embedding: own sighting first | Thumbnail: own sighting first | Lowest / median score of the thumbnail with its own sighting |
|---|---:|---:|---:|
| `s05_finetuned` | 2,652 of 2,652 | 2,423 of 2,652 (91.4 %) | 0.151 / 0.908 |
| `s05_default` | 2,652 of 2,652 | 2,273 of 2,652 (85.7 %) | 0.776 / 0.972 |

The thumbnail is not what the sighting embedding is computed from: it is the crop of the single largest box over all frames, while the embedding averages the 10 largest of 30 evenly spaced candidate crops (Sections 2.4 and 2.6). In the 229 queries of `s05_finetuned` where another sighting ranks first, that sighting shows the same GT vehicle in 100 and comes from the same camera in 91 (a fragment of the same track, or another vehicle in the same view); the own sighting ranks second in 113 and within the first five in 172. The lowest scores come from tracklets whose box switches to another vehicle: in `S05_c034_003843`, the largest box covers a vehicle leaving the image at the edge, the later boxes a distant one.

**Accuracy through the API.** Photo search with one query per GT tracklet of S05 (1,779 queries of 337 vehicles): the crop of its largest GT box, cut with the crop function of the package (margin 5 %, longest side 512 px); the query's camera excluded; a hit is correct if its GT label (Section 2.7) is the query's vehicle; the 3 queries without any correct sighting in the gallery count as zero. Recall@5 is the share of queries with a correct sighting among the first five. The metrics were computed (a) from `Searcher.search` with `top_k=None` and `exclude_cameras=[camera]`, (b) directly, from query embeddings computed in batches of 64 and a NumPy matrix product, and (c) from `score()` applied to the batch of the query embeddings of (a), as the experiments will call it:

| Index | (a) API: mAP / Rank-1 / Recall@5 | (b) direct | (c) `score()` on the batch |
|---|---|---|---|
| `s05_finetuned` | 0.6466 / 0.7465 / 0.8960 | 0.6466 / 0.7459 / 0.8960 | 0.6466 / 0.7465 / 0.8960 |
| `s05_default` | 0.3743 / 0.5571 / 0.7156 | 0.3743 / 0.5571 / 0.7156 | 0.3743 / 0.5571 / 0.7156 |

- (a) and (c) agree exactly for every query: every hit score of every search equals the corresponding entry of the batch score matrix bit for bit (1,779 of 1,779 queries in both indexes), so the experiments measure the scores and rankings of the demo.
- (a) and (b) agree to at most 6 × 10⁻⁵ in mAP and one query in Rank-1; the average precision of single queries differs in 252 (`s05_finetuned`) and 823 (`s05_default`) of the 1,779 queries, by at most 0.083. The query embeddings of (b) differ from those of the API by up to 0.0021 (cosine ≥ 0.99992) because the GPU computes in fp16 and the result depends slightly on the batch size; on the CPU (fp32) the difference between one photo and a batch is 1.1 × 10⁻⁶.
- These values check the API; they are not the evaluation of the project: the query crops come from the same videos as the gallery, and the GT labels of detected tracklets follow the rule of Section 2.7. With the protocol of Section 6.1 (queries with at least one correct sighting only), `s05_default` gives mAP 0.375, close to the 0.373 of Section 6.1, which used crops of at most 320 px.

**Latency.** `s05_finetuned`, median (90th percentile) over 100 GT query crops (median size 502 × 300 px) after 10 warm-up queries; the search returns the top 10 without filters; no other job used the GPU, the system load average was below 2.5 at the start:

| Device | Embedding | Search | Total | Embedding of a 1920 × 1080 photo | `Searcher()` |
|---|---:|---:|---:|---:|---:|
| GPU (fp16) | 12.9 ms (15.3) | 0.81 ms (1.19) | 13.7 ms (16.4) | 24.0 ms | 10.9 s |
| CPU (fp32, 12 threads) | 273 ms (289) | 1.10 ms (1.46) | 274 ms (290) | 285 ms | 9.4 s |

- The search takes 0.86 ms (GPU process) and 1.08 ms (CPU process) with one camera excluded, and 5.7 ms and 8.2 ms with `top_k=None`, where creating the 2,652 hit records dominates. The experiments should call `score()` for many queries rather than `search_embedding()` with `top_k=None`.
- `Searcher()` is dominated by the model: loading the index takes 0.03 s; the rest is reading the checkpoint (1.8 GB, including its SHA-256 check) and building the model, with the files in the operating system's cache.

**Command line and supporting frames.** A GT query crop of vehicle 408 from c023 (`--exclude-cameras c023 --top-k 5`, `s05_finetuned`) returned five sightings of this vehicle in c018, c020, c024, c025 and c026 (scores 0.847 to 0.664). `sighting_frames` of the first two hits drew the box on that vehicle in all frames, including the frames where it enters or leaves the image at the edge.

---

## 8. Linking and suggested timelines (`link.py`, `suggest.py`)

The tracker fragments vehicles, and one vehicle is usually seen by several cameras, so the sightings of one vehicle are scattered over the ranked list of a search. The linking groups them offline, independently of any query; at query time, `suggest()` ranks the groups by the query's scores and returns each as a suggested timeline. The settings are selected in `experiments/timeline_linking`.

### 8.1 Linking (`link.py`)
`link(index, method, threshold, k=None, gate=None)` returns the group id of every sighting (int64 [N]). It runs separately on each scenario of the index, so a group never spans two scenarios, and it is deterministic: it uses only the sighting embeddings and the synchronized times. The similarity of two sightings is the dot product of their L2-normalised embeddings, computed in double precision with `np.einsum` (exactly symmetric, independent of BLAS threads).

| Method | Groups |
|---|---|
| `components` | Connected components of the graph whose edges join sightings with similarity ≥ `threshold`. Edges are taken in decreasing similarity (ties: lower rows first) and an edge whose two groups conflict is skipped. Without conflicts this is exactly the set of connected components, i.e. single linkage cut at the threshold. |
| `average` | Average-linkage agglomerative clustering: the two groups with the highest mean pairwise similarity are merged, among the pairs of groups that do not conflict and that the gate connects, while that mean is ≥ `threshold`. Without conflicts and gate it equals SciPy's average linkage cut at distance 1 − `threshold`. |
| `mutual_knn` | As `components`, on the edges between mutual k nearest neighbours with similarity ≥ `threshold`; the neighbours of a sighting are its `k` most similar sightings among those it may be linked to (no conflict, allowed by the gate). |

- **Constraint (always on):** two sightings of the same camera whose frame ranges overlap (equivalently, whose synchronized time ranges overlap) show two different vehicles and never share a group. Two groups conflict when any of their pairs does. No constraint applies across cameras: cameras of one scenario can see the same vehicle at the same moment.
- **Time gate:** decides which pairs of sightings may be linked directly. `components` and `mutual_knn` use only the edges the gate allows; `average` merges two groups only if the gate allows at least one pair between them. Gates: `none` (every pair), `max_gap` (pairs whose time ranges are at most `seconds` apart; 0 when they overlap) and `range` (the camera-pair travel-time prior of Section 8.5). With `max_gap`, a group may span longer than `seconds` through a chain of links, but its sightings in time order never leave a gap above `seconds`.
- **Further gates:** a gate is an object with `name`, `params` (JSON-serialisable, stored in the manifest) and `allowed(sightings)`, which returns a symmetric boolean matrix over the sighting records of one scenario. `link()` accepts such an object directly; a gate that is to be stored in an index (as `range`, built on camera-pair travel times) is added as a class in `link.GATES` and its name in `index.LINK_GATES` (a test checks that the two agree). `write_linking()` refuses, before writing any file, a gate that `load_index()` would reject (a name outside `index.LINK_GATES` or parameters that are not JSON-serialisable or not valid for the gate).
- **Run time:** on the S02 index of `experiments/detector_tracker_search` (544 sightings) each method takes at most 0.13 s; on a synthetic index of 2,700 sightings of 768 dimensions, `components` takes 1.8 s, `mutual_knn` 2.1 s and `average` 5.5 s.

### 8.2 Command line

```bash
uv run python -m vehicle_search.link --index cache/indexes/s05_default --method components --threshold 0.6
uv run python -m vehicle_search.link --index cache/indexes/s05_default --method mutual_knn --k 3 --threshold 0.5 --max-gap 60 --group-score mean
uv run python -m vehicle_search.link --index cache/indexes/s05_default --remove
```

| Option | Meaning |
|---|---|
| `--index` | Index directory; the linking is written into it and replaces an earlier one |
| `--method` | `components` (default), `average` or `mutual_knn` |
| `--threshold` | Similarity threshold (required) |
| `--k` | Neighbours of `mutual_knn` (required for it, rejected for the others) |
| `--max-gap` | `max_gap` time gate in seconds; without it, no gate |
| `--group-score` | Group score stored with the linking: `max` (default), `mean` or `top3_mean` |
| `--remove` | Remove the linking |

The output is the stored `linking` entry, a summary of the groups (number, singletons, largest group, groups with several cameras) and the time of the linking.

### 8.3 Suggestions (`suggest.py`)
`suggest(index, scores, top_k=3, threshold="manifest", scenario=None, cameras=None, exclude_cameras=None, group_score="manifest", exclude=None)` takes an index with a linking and the scores of one query against all its sightings (`search.score(q, index)`, [N] or [1, N]) and returns a `SuggestionResult`; `suggest_embedding(index, vector, ...)` computes the scores itself. No model is involved.

- **Filters:** as in `search_embedding()` (Section 7.1). A sighting outside the filters is not searched: it is left out of its group, and a group without a searched sighting is not suggested. The group score and every value of a suggestion are computed over its searched sightings.
- **Excluded sightings:** `exclude` takes sighting ids (a string or a collection of strings; `None`, the default, excludes none) that are treated like sightings outside the filters: they are not searched, not counted in `searched`, not shown in any suggestion, and do not make their group a candidate; the demo passes the sightings that the user rejected for the query. An id that is not in the index raises `ValueError`.
- **Threshold** (the argument of Section 7.3): a group is suggested if **at least one** of its searched sightings scores at or above the threshold; all its searched sightings are then shown, including those below it, because the linking vouches for them. Hence, without `exclude`, there is a suggestion exactly when `search_embedding()` with the same filters and threshold finds a hit; with `exclude`, which `search_embedding()` does not have, exactly when it finds a hit that is not excluded. Without a cut, every group with a searched sighting is a candidate.
- **Group scores:** over the scores of the group's searched sightings: `max`, `mean`, `top3_mean` (the mean of the three highest, or of all when there are fewer). `"manifest"` takes the group score stored with the linking; for an `Index` whose `groups` were set without a stored linking (as in the experiments), the group score must be passed explicitly. With `max`, the first suggestion always contains the first hit of the search.
- **Ranking:** decreasing group score; ties by the search rank of the group's best sighting.

`SuggestionResult`: `found`, `suggestions` (best first), `threshold` (applied, or `None`), `group_score`, `searched` (sightings after the filters) and `candidates` (groups that could be suggested; may exceed `top_k`); `to_dict()` gives the JSON form. Each `Suggestion` holds what a timeline card shows:

| Field | Content |
|---|---|
| `rank`, `group` | Rank (from 1) and group id |
| `score` | The group score that ranked it |
| `mean_similarity` | Mean score of its sightings against the query |
| `sightings` | Its sightings as `Hit` records (Section 7.2) in time order (start time, end time, row); `Hit.rank` is the sighting's rank among the searched sightings in the search without a cut: without `exclude` its rank in `search_embedding()` with the same filters and no cut; with `exclude` the excluded sightings are not counted, so the rank can be lower than there |
| `camera_path` | Cameras in time order, consecutive repeats merged, for example `["c026", "c027", "c028"]` |
| `num_sightings`, `num_cameras` | Counts |
| `start_time`, `end_time` | Synchronized time (s) of its earliest start and latest end |
| `scenario`, `rows` | Its scenario, and the rows of its sightings |

### 8.4 Verification
`tests/test_link.py` (39 tests) checks the three methods on hand-built cases (chains, merge order, mutual neighbours, the time gate, a custom gate object, the refusal to store a gate that `load_index()` would reject, before any file is written, and a `ValueError` for a gate with wrong or missing parameter names in `make_gate()`, `link()` and `write_linking()`), `components` against SciPy's connected components and `average` against SciPy's average linkage on random indexes without conflicts, the constraint on random indexes for every method and gate, the per-scenario linking, determinism and group numbering, the storage, replacement and removal of a linking, its validation by `load_index()` (15 corrupted cases, overlapping and cross-scenario groups, a stray `groups.json`), the repair of a broken linking (lost, mismatched or corrupt `groups.json`) through the API and the command line, an index without sightings, and the command line. `tests/test_range_gate.py` (9 tests) checks the time gate `range` and its table (Section 8.5): allowed and refused pairs, including the inclusive bounds of the widened range and a pair that overlaps in time but travels too briefly; the window for a camera pair without a learned range and for two sightings of one camera, with the same-camera constraint still in force; the direction (refused against the learned direction, allowed with `directed=False`); equality with a scalar implementation of the rule of `experiments/travel_time` on random indexes, symmetry, and the constraint for every method; the refusal of invalid tables (missing fields, a negative window, a non-finite margin, `lo > hi`, a range for one camera, a missing or non-mirrored reverse range) and parameters; the storage of a `range` linking and its reload; the learning on a hand-built GT and the command line; JSON files in the table directory that are not Range tables, which are skipped; and the stored S04 table (its counts, the S05 coverage, and, when the dataset is present, that it equals a new learning from the S04 GT). `tests/test_suggest.py` (11 tests) checks the ranking under the three group scores, ties, the card values, the filters, excluded sightings (including a group whose only sighting at or above the threshold is excluded, which is not suggested), the threshold semantics, bad inputs (including groups without a stored group score), and on random indexes that a suggestion exists exactly when the search finds a hit, also when sightings are excluded (a hit that is not excluded), that the first suggestion holds the first such hit under `max`, that no suggestion holds an excluded sighting, and that every suggested sighting carries its search rank and score.

### 8.5 Camera-pair travel-time prior (`range_prior.py`, gate `range`)
The time gate `range` applies the camera-pair travel-time **Range prior** of `experiments/travel_time` (its `learn_range_prior`, `time_ok` and `range_mask`, with the same settings) to the linking. The prior is learned from the GT of one scenario and applied, by camera id, to a scenario with the same cameras and other footage: CityFlowV2 camera ids name one physical camera in every scenario, and S04 and S05 share c016 to c029 and c033 to c036.

- **Learning** (`range_prior.learn(root, scenario, apply_to)`). One GT tracklet per camera and GT id, from its first to its last annotated frame, in synchronized time (Section 4.1: the offset of `cam_timestamp/<scenario>.txt` + (frame − 1) / fps, the frame rate read from the video as in a build). For every ordered camera pair (A, B), A ≠ B, the range [lo, hi] is the minimum and maximum of centre(B) − centre(A) over the pairs of GT tracklets of one vehicle in A and B; the global window is the 99th percentile of the gaps between such tracklets (0 when they overlap), over all ordered pairs.
- **Gate** (`link.RangeGate(table, directed=True)`). Two sightings i, j of cameras A ≠ B whose ordered pair has a range may be linked directly when centre(j) − centre(i) lies in [lo − m, hi + m], m = 10 s + 0.25 · (hi − lo) (`margin_seconds`, `margin_fraction`; bounds included). A pair of cameras without a range, and two sightings of one camera, may be linked when their time ranges are at most the window apart. `directed=False` also allows the opposite direction of travel (centre(i) − centre(j) in the same interval). The table must hold the range of (B, A) as the negated range of (A, B), as a learned table does, so that the gate is symmetric; the same-camera constraint of Section 8.1 still applies. The gate's parameters are the four fields of the table that it reads and `directed`, so that a `range` linking can be stored in an index (`write_linking()`).
- **Table** (JSON in `priors/`): `prior` (`"range"`), `source`, `learned_from`, `apply_to` (the scenarios the table is meant for), `window_seconds`, `margin_seconds`, `margin_fraction`, `counts` and `ranges` (`{A: {B: [lo, hi]}}`). `range_prior.table_for(scenario)` returns the stored table whose `apply_to` holds the scenario, or `None` (`range_prior.tables()` skips JSON files whose `prior` is not `"range"`); the demo uses it for `--time-prior range` (`demo/README.md`, Section 1).

```bash
uv run python -m vehicle_search.range_prior --scenario S04 --apply-to S05 --out priors/range_s04.json
```

**Stored table** `priors/range_s04.json`, learned from the S04 GT for S05: 71 vehicles, 319 GT tracklets, 1,872 same-vehicle ordered pairs over 572 ordered camera pairs (324 of them with a single example, so that their range is one value ± 10 s), and a global window of 148.779 s. Of the 342 ordered camera pairs of S05, 306 have a range; the other 36 all involve c010, which is not in S04. These are the numbers of `experiments/travel_time` (its README, Sections 2.2 and 5.1), and the window and all 572 ranges are identical to those of its `learn_range_prior` on the S04 GT (checked with its code, difference 0.0). On the final S05 index, re-linking with this gate in place of `max_gap` 60 s takes 3.8 s on the CPU and lowers the F1 of the first suggestion and the B-cubed F1 of the linking, also with the window set to the 60 s of the stored gate (`dict(table, window_seconds=60.0)`), which leaves the camera-pair ranges as the only difference (a post-hoc diagnostic, `experiments/timeline_linking`, Section 9.1); the stored linking of the index is unchanged.

---

## 9. Contents of this directory

| File | Content |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv project and installable package |
| `configs/default.toml` | Default build configuration |
| `vehicle_search/dataset.py` | Dataset access: cameras, videos, ROI, GT, time offsets, synchronized time |
| `vehicle_search/config.py` | Configuration loading, defaults and validation |
| `vehicle_search/cache.py` | Stage cache keys and atomic writes |
| `vehicle_search/detect.py` | YOLO26x and RT-DETRv2 detection |
| `vehicle_search/track.py` | NMS and ultralytics trackers on cached boxes |
| `vehicle_search/tracklets.py` | Tracklet filter |
| `vehicle_search/crops.py` | Candidate crops, thumbnails, selection and aggregation |
| `vehicle_search/embedders.py` | Embedders and the checkpoint loader |
| `vehicle_search/gt.py` | GT labels of tracklets (evaluation only) |
| `vehicle_search/index.py` | Index writing, loading and validation |
| `vehicle_search/build_index.py` | Command line and `build()` |
| `vehicle_search/search.py` | Search API, scoring, supporting frames and the search command line |
| `vehicle_search/link.py` | Linking of sightings into groups, time gates, storage in the index and its command line |
| `vehicle_search/range_prior.py` | Camera-pair travel-time table of the gate `range`: learning from GT, lookup by scenario, command line |
| `priors/range_s04.json` | The table learned from the S04 GT, for S05 (Section 8.5) |
| `vehicle_search/suggest.py` | Suggested timelines of a query from a linked index |
| `tests/` | Unit tests (fast) and embedder tests (`-m slow`) |
