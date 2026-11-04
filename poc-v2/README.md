# Gradio demo: recommended architecture (v2) PoC

Related sections: `../experiments/REPORT.md` §9.5 (recommended architecture), §9.6 (per-architecture run scripts), `../experiments/numpy-bug.md` (rationale for the environment choice)

The data flow of the pipeline (distinction between GT and inference results, stages of offline indexing and online query, how to add new CCTV video) is described in `PIPELINE.md`.

---

## 1. Overview
A functional-verification demo that implements the recommended architecture of `../experiments/REPORT.md` §9.5 as-is. The UI is kept minimal; the focus is on confirming that each stage of the architecture actually works.

Terms used in the demo and in this document:
- **Sighting:** one continuous track of one vehicle in one camera. The experiment report and the code (`arch_lib.py`, the `tracklets` key of `index.json`) call it a *tracklet*.
- **Route:** sightings in different cameras that the offline clustering grouped as the same vehicle.
- **Sighting number (#):** the position of a sighting in the score ranking of one search. It is the same in every tab, also after re-ranking.

| Stage of the recommended architecture | Implementation | Description |
|---|---|---|
| Detection → tracking → track filter | `core.build_index` (reuses `arch_lib`) | YOLO26x 640 → BoT-SORT (no GMC or Re-ID) → length, ROI and stationary-vehicle filters |
| Crops → Re-ID → sighting embedding | 〃 | 5 crops per sighting → fine-tuned SigLIP2-B (`ft_siglip2b_s134`) → average weighted by box size |
| Sighting index | `index.npz` | numpy matrix (FAISS unnecessary up to 1 million entries, §9.3.7) |
| Route index | `clusters` in `index.json` | Cross-camera average-linkage clustering (τ 0.75) + camera-pair travel time prior (training GT) + no temporal overlap within the same camera |
| Sightings / route candidates | `Engine.sightings`, `Engine.vehicles` | Photo → sightings / routes (mean embedding over multiple views) scoring at least the threshold |
| "Not found" | `core.NOT_FOUND_THRESHOLD` | Shown when the top-1 score is below the threshold set on S02 (0.654) |
| User confirmation → time re-ranking | `Engine.reorder_by_time` | Moves candidates that violate the camera-pair time prior relative to the confirmed sighting to the end |
| Timeline · map | `timeline_figure`, `map_figure` | Bar chart over synchronized time; route over the camera positions obtained from the calibration homography (full view + zoom) |
| Frames of a sighting | `Engine.support_frames` | Boxes drawn on the first, largest-box and last frames of the sighting |
| Route video | `Engine.route_video` | Original clips of a route's sightings in time order, with our tracker's box, a zoom inset and a header (sighting #, position in the route, camera, time, score, GT mark). Each sighting is encoded to H.264 in parallel and the parts are joined without re-encoding |
| Help | `help_text.py` | Step-by-step tutorial and full description behind the `❓ Help` button |

For scenarios with dataset GT (S01–S05), each sighting is tagged with a GT vehicle ID during indexing (same rule as `exp5a`), and the correctness of each result (✓/✗) is shown alongside it. GT is not used in the search itself.

---

## 2. Runtime environment (`../envs/demo-py312`; `poc-v2/.venv` is a link)
| Item | Choice | Reason |
|---|---|---|
| Python | **3.12** (conda-forge) | Unaffected by the `LOAD_FAST_BORROW`-related problems of 3.14, same as the environment used for metric evaluation, and the broadest CUDA wheel support |
| NumPy | **2.x** (2.5.4, conda-forge OpenBLAS build) | The recommended architecture does not use SAM, so there is no `numpy<2` constraint. Only official distributions are used, which avoids a build without BLAS (`../experiments/numpy-bug.md` §8) |
| torch / torchvision | 2.10.0 / 0.25.0 (cu128) | Same versions as in the experiments. Supports RTX 5090 (Blackwell) |
| ultralytics / transformers | 8.4.199 / 5.22.1 | Same versions as in the experiments, so the §9 results are reproduced exactly |
| gradio | 6.31.0 | Demo UI |
| ffmpeg | 9.0.2 (conda-forge, GPL build with libx264) | Route video in H.264 MP4, which every browser plays. OpenCV from pip has no H.264 encoder; without ffmpeg the demo falls back to VP8 WebM (about 8 times slower to build and 5 times larger) |

- **Environment restoration:** `./setup_env.sh`. Creates the conda (mamba) environment in `../envs/demo-py312` from `environment.yml` and creates the `.venv` link. Same approach as experiments and poc-sam.
  - Python and NumPy are installed from conda-forge.
  - The remaining packages are installed with pip from `requirements.lock.txt` (exact versions of 99 packages, PyTorch cu128 index).
- After installation, the `elision_check.py`, BLAS and CUDA checks are run. Disk usage is about 9 GB.
- The SAM3 family is not included. If mask visualization is needed, use `arch_d_sam3_search.py` in the `../poc-sam/` environment.

---

## 3. Usage
All commands are run from `poc-v2/`.

```bash
# 0) Environment setup (once)
./setup_env.sh

# 1) Offline indexing (once per camera set)
./run_safe.sh 10G logs/demo_index.log .venv/bin/python build_index.py --scen S05 --max-frames 1000 --out index/S05_1000
#   Some cameras only:  --cams c016 c017 c018 c020 c021 --max-frames 400
#   Arbitrary videos:   --videos a.mp4 b.mp4 --offsets 0 12.5 --fps 10   (no GT, ROI or time prior)
#   Other detector:     --detector dfine-x   (accuracy +2 pp, 3.4× slower, §9.3.1)

# 1-1) Accuracy evaluation (index with GT); --tau / --time-prior as for the server below
.venv/bin/python evaluate_index.py --index index/S05_1000 --tau 0.70 --time-prior either

# 2) Run the demo → open http://localhost:7860 in a browser (on WSL2, forwarded automatically to the Windows browser)
./run_safe.sh 8G logs/demo_app.log .venv/bin/python app.py --index index/S05_1000 --tau 0.70 --time-prior either
#   Route settings (route-analysis.md §7): without them, the routes stored in the index are used (τ 0.75, ordered prior).
#     --tau 0.70           re-cluster the stored embeddings with this threshold at start (0.02 s, no re-indexing)
#     --time-prior either  accept a camera-pair travel time in either direction (clustering and tab 3 re-ranking)
#   Other options: --port 7860, --host 0.0.0.0 (access from other devices), --gpu-fraction 0.3, --share (public link, off by default)
```

### Screen flow
The on-screen text is in English. Clicking the **`❓ Help`** button at the top right opens the tutorial panel. The panel consists of the following.
- 11-step guide: overview, query, settings, result line, the 3 tabs, timeline, map, route video, limitations. Navigate with `◀ Previous` / `Next ▶`, or jump to a topic.
- `Load example query`: loads vehicle 420 (a route across 6 cameras) as the query.
- `All topics on one page`: shows the full guide expanded on a single page.

Short gray hint texts below the input fields describe what each component means.

1. **Query input:** upload a photo (`Query photo`) or pick a GT vehicle under `...or pick a vehicle from the dataset`.
   - When a dataset vehicle is picked, the crop is taken from the camera in which that vehicle appears largest, and that camera is excluded from the results (correctness marks available).
   - The source camera of an uploaded photo is unknown, so the search runs without exclusion.
2. **`Search` →** the top of the results shows how many sightings and routes reach the threshold, or "Not found" and, for a dataset query, a GT-based summary (`Ground-truth check`).
3. **`1. Sightings`:** a table of the sightings scoring at least the threshold (#, camera, synchronized time, score, correctness). Clicking a row shows 3 raw frames of that sighting with its box drawn below the table.
4. **`2. Route candidates`:** a table of the routes scoring at least the threshold. The `Path` column lists each sighting of the route as `camera@start (#)`. Choosing a route in `Route candidate` immediately switches the timeline and map below to that route.
5. **`3. Confirm a sighting`:** confirming a sighting judged correct (`Sighting # you confirm` → `Confirm`) re-sorts the list by the time prior and suggests a timeline consisting of the confirmed sighting and the best sighting per camera (time-consistent and above the threshold). The re-ranked sightings (those of tab 1) are shown in a table, and every row keeps its # from tab 1. Clicking a row shows that sighting's 3 raw frames with its box inside tab 3. Sightings can be added or removed with the checkboxes and redrawn with `Redraw timeline`.
6. **Route video:** `▶ Make a video of the route shown above` joins the original clips of the sightings of the route currently on the timeline and map (from tab 2 or tab 3) in time order, without transition screens. The header shows the sighting number (#), its position in the route, the camera, the synchronized time of the frame, the score and the GT mark; our tracker's box is drawn in green, with an enlarged inset when the vehicle is small. `Playback speed` (0.5x, 1x default, 2x, 4x) sets the browser's playback rate, also during playback; the video is always built with every frame.

### Reading the timeline and map
Clicking the timeline or map image (or the full-screen button at its top right) enlarges it to full screen; clicking again or pressing Esc restores it. The download button saves it as PNG.

**Timeline (`Timeline`)**
- The horizontal axis is the synchronized time (s), with all cameras aligned to the same clock; the vertical axis lists the cameras of the displayed sightings (sorted by name).
- Each bar is one sighting. Its left end is the time the vehicle was first captured in that camera, and its right end is the time it was last captured.
- The bar color indicates GT-based correct (green), incorrect (red) or unknown (blue, uploaded photo). A thick black border marks a sighting confirmed by the user. The number on the right is the similarity to the query.
- The dotted line is the travel route connecting the bar centers in order of start time.
- The gaps between bars are the travel times between cameras. Overlapping bars from different cameras indicate cameras that view the same intersection (e.g., c020 and c021). If bars of distant cameras overlap, a false detection is likely.

**Map (`Map`)**
- Gray dots are the road positions viewed by the indexed cameras. The ROI center is converted to GPS with the calibration homography and plotted in meters east and north of the center of the cameras. These are not camera mounting positions, and there is no background map.
- Numbered circles mark the cameras of the displayed sightings in chronological order (1 is the earliest sighting, purple → yellow). Orange arrows show the move to the next sighting.
- The left panel shows all cameras, and the right panel a zoom around the route. The red rectangle on the left marks the zoomed area. Cameras at the same intersection are within a few tens of meters of each other, so they are checked in the zoom panel.
- Reading map distances together with timeline gaps allows a plausibility check via speed. Example: vehicle 420 moves from c018 (0–5 s) to c027 (90–100 s), about 1 km in about 90 s (about 40 km/h).

---

## 4. Verification results
Verified on a laptop GPU (RTX 5090 Laptop) with the 19 S05 cameras × the first 1000 frames (100 s). This is the same sample as the full architecture comparison in §9.4.

| Item | Result |
|---|---|
| Indexing | 5 min 27 s. 634 sightings, 91 multi-camera routes, 37 MB index |
| Search latency | Query embedding + both rankings: 45 ms on average (p95 75 ms). About 1.1 s including the server HTTP round trip |
| 96 dataset queries (GT vehicles that appear in 2 or more indexed cameras, query camera excluded) | Sightings R1 0.750, camera recall@10 0.845 / route candidates R1 0.729, camera recall@10 0.885 (stored routes) |
| Route settings `--tau 0.70 --time-prior either` | Route candidates R1 0.677, camera recall@10 0.920 (sightings unchanged); 124 multi-camera routes instead of 91. Tab 3 default timeline: camera recall 0.615 → 0.638, precision 0.941 → 0.936 |
| Threshold decision | Fraction of correct sightings among those above the threshold: 0.682. Queries shown as "Not found" although a correct match exists: 14.6% |
| Server operation | Correct operation verified by calling query selection → search → confirmation → frames of a sighting → route view in sequence on the running server with `gradio_client` |

- The figures are at a similar level to architecture A (R1 0.777, camera recall@10 0.822) and architecture C (0.807, 0.871) in §9.4. A direct comparison is difficult because the query protocols differ: the demo uses 1 crop per vehicle (the largest box) as the query, whereas §9.4 used every GT tracklet (sighting) as a query.
- With vehicle 332 (captured in c019) as the query, the top 4 sightings are all correct. Route candidate 1 is c018 → c020 → c021 (3/3 correct), and after a sighting is confirmed, candidates that violate the time prior are pushed down.
- The default transfer format of the Gradio image component (WebP) is lossy compression, which lowered query scores by about 0.02. Query images are therefore configured to be exchanged as PNG.

---

## 5. Limitations
- **Threshold:** the "Not found" threshold (0.654) was set on a gallery of sightings built from GT boxes. The score distribution may differ for the gallery of detected sightings and for user photos, so the threshold is left adjustable with the on-screen slider.
- **User photos:** performance on photos whose quality and angle differ from CCTV footage, such as phone photos, was not verified (no ground-truth data).
- **Time prior:** camera-pair travel times are available only for S02 (←S01) and S05 (←S04), which have training GT. S06 and arbitrary videos are searched by appearance only.
- **Map:** camera positions are approximations obtained by converting the ROI center with the homography, and there is no background map.
- **Scope:** the query is 1 photo, and the index covers only the first N frames of each video. Service-level concurrency and storage for multiple simultaneous users were not considered.
- **Not implemented:** SAM mask visualization and text-attribute search ("red pickup truck") are optional features of the recommended architecture and were excluded from this PoC.
