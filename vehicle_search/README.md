# vehicle_search: offline indexing pipeline

`vehicle_search` builds the search index of the vehicle search system from CityFlowV2 video. Given one photo of a vehicle, the system ranks the **sightings** in the index, where a sighting is one tracklet of a vehicle in one camera. The index holds one embedding per sighting together with its camera, synchronized time span, per-frame boxes and a thumbnail.

```
video ─► detection ─► tracking ─► tracklet filter ─► candidate crops ─► crop embeddings ─► selection + aggregation ─► index
         (GPU)        (CPU)        (CPU)              (CPU)              (GPU)               (CPU)
```

The package has three kinds of consumers:

| Consumer | Uses |
|---|---|
| Search demo | `load_index()` and `embedders.load_for_index()`; reads only the index directory |
| Detector × tracker comparison | `build_index.build()` with one configuration per combination; detections are computed once per detector and every tracker replays the cached boxes |
| Matching method and "Not found" threshold experiments | `load_index()` plus the optional `gt_labels.json` of an index built with `--gt-labels` |

The stages follow the detected-tracklet setup of `experiments/crop_selection` (its README, Sections 2 and 7) and reproduce its tracklets and photo-search accuracy (Section 6).

---

## 1. Installation and use

The directory is a uv project with an installable package of the same name (Python 3.12, torch 2.10.0 with CUDA 12.8 on Linux and Windows, transformers 5.22.1, ultralytics 8.4.199).

```bash
cd vehicle_search
uv sync
uv run python -m vehicle_search.build_index --config configs/default.toml --scenarios S05 --out cache/indexes/s05_default
```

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

**Tests.** `uv run pytest` runs the fast CPU tests (NMS, tracklet filter, synchronized time, crop selection and aggregation, index round trip and validation, cache keys, configuration, input checks of a build, truncated videos, `load_for_index`); only `test_load_for_index.py` imports torch, and it does not use the GPU. `uv run pytest -m slow` runs the embedder tests, which download the SigLIP2 weights and use the GPU when available.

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

RT-DETRv2 scores every query against every class, and the post-processing of transformers keeps the highest-scoring (query, class) pairs, so one query can yield the same box twice, for example as car and as truck. The detector reproduces that selection with the query index kept (sigmoid scores, top-k over the flattened query × class scores with k = number of queries, label = index mod classes, query = index div classes, boxes converted and scaled as in transformers), applies the score threshold and the label filter, and keeps only the highest-scoring vehicle label of each query; the result is the library's output minus these duplicates (Section 6.3). Overlapping boxes from different queries remain at this score threshold. NMS before tracking is off by default; `experiments/detector_comparison` selected class-agnostic NMS at IoU 0.40 on S02 (`nms.enabled = true`, `nms.iou = 0.4`).

### 2.2 Tracking (`track.py`)
- **Optional NMS:** class-agnostic greedy NMS per frame; a box is dropped when its IoU with a higher-scoring box exceeds `nms.iou`. Off by default.
- **Trackers:** the trackers built into ultralytics 8.4.199, by name: `bytetrack` (default), `botsort`, `fasttrack`, `tracktrack`. The default is provisional until the detector × tracker comparison; ByteTrack is the only tracker verified end to end (Section 6.1). Each is created from its ultralytics YAML file with optional overrides (for example `track_buffer`).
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

A build is defined by a TOML file; `configs/default.toml` states the defaults. Settings left out take the code defaults. Unknown sections and keys, sections that are not tables, and values of the wrong type or out of range are rejected with a message naming the key: `selection.k`, `crops.candidates`, `crops.max_side`, `filter.min_frames` and `run.workers` are integers, `crops.margin`, `filter.min_roi_share`, `filter.min_move` and `nms.iou` finite numbers, `nms.enabled` a boolean, and the `[paths]` entries and `tracker.name` strings. Relative paths in a configuration file (`[paths]`, the YOLO26x `weights`, the `finetuned` `checkpoint`) are resolved against the `vehicle_search` directory; the `checkpoint` argument of `embedders.load_for_index()` is not (Section 2.5).

| Section | Keys (default) |
|---|---|
| `[paths]` | `dataset` (`../dataset/AICity22_Track1_MTMC_Tracking`), `cache` (`cache`) |
| `[detector]` | `name` (`yolo26x`) and the settings of that detector (below) |
| `[nms]` | `enabled` (`false`), `iou` (0.7) |
| `[tracker]` | `name` (`bytetrack`, provisional); `[tracker.overrides]`: any key of the tracker's ultralytics YAML |
| `[filter]` | `min_frames` (10), `min_roi_share` (0.5), `min_move` (0.75) |
| `[crops]` | `candidates` (30), `margin` (0.05), `max_side` (512) |
| `[selection]` | `method` (`largest`), `k` (10), `aggregation` (`area`) |
| `[embedder]` | `name` (`siglip2_b_256`) and the settings of that embedder (below) |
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
| `matching` | `{"method": "cosine", "params": {}}`: score = dot product of the L2-normalised query and sighting embeddings |
| `threshold` | Similarity threshold below which the demo reports "Not found"; `null` until it is chosen. Readers accept `null`. |
| `code` | `git_commit` of the checkout and `git_dirty` (uncommitted changes under `vehicle_search/`); both `null` outside git. Cached stages may have been computed by earlier code than the recorded commit: a cache entry is recomputed only when its key changes, which for a change of the code requires the stage's `VERSION` to be bumped (Section 5) |
| `cache_keys` | Key of each cached stage the index was built from (Section 5) |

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
`load_index(path)` returns an `Index` with `manifest`, `sightings`, `embeddings`, `box_rows`, `box_offsets`, `boxes(i)` and `thumbnail(i)`. It raises `IndexFormatError` with the path and the reason when a file cannot be parsed, a file or manifest field is missing or has the wrong type (`matching`, `counts`, `embedding_dim`, `config` and `models`, which must hold an `embedder` object, the lists `scenarios` and `cameras`, the fields of each sighting record), the format version is not 1, the matching method is unknown, the threshold is neither `null` nor a finite number (booleans are rejected), the counts of sightings, embedding rows and box offsets disagree, the embedding dimension differs from `embedding_dim`, an embedding is not finite or not unit-length (tolerance 1e-3), the box offsets are inconsistent (they are compared as signed integers), a sighting id is duplicated or contains other characters than letters, digits, `_` and `-`, a thumbnail path is not `thumbs/<sighting_id>.jpg`, a sighting's `num_detections` differs from its number of box rows, or a thumbnail is missing.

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
S05 (19 cameras, every frame) was indexed with the default configuration (YOLO26x + ByteTrack, the default tracklet filter, no extra NMS) and `--gt-labels`, and compared with `experiments/crop_selection/results/yolo_tracklets_S05.json` and its cached tracklets. The YOLO26x weights file is the same (SHA-256 `9fdd44a3…7003e92`).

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

## 7. Contents of this directory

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
| `tests/` | Unit tests (fast) and embedder tests (`-m slow`) |
