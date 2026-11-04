# Demo pipeline: how it works

Related documents: `README.md` (usage), `../experiments/REPORT.md` §9.5 (recommended architecture), §9.3 (rationale for each stage)

---

## 1. Summary

- **Every search result shown on screen is an inference result of our pipeline.** This covers detection, single-camera tracking, cross-camera linking (vehicle candidate = route), scores, ranks, re-ranking, and the routes on the timeline and map. S05 Ground Truth (GT) is not used anywhere in the search process.
- **S05 GT is used in only two places.**
  1. Query selection: the "dataset vehicle picker" list and the position of the query crop (GT box)
  2. Grading marks: ✓/✗, `Correct (GT)`, `Ground-truth check`. These are labels attached by matching our tracklets against GT boxes.
- **Some components were trained or tuned in advance on the GT of other scenarios.** This follows the data split policy (training S01, S03, S04 / validation S02 / test S05).

| Component | GT used |
|---|---|
| Re-ID model fine-tuning | S01, S03, S04 |
| Camera-pair travel time range | S04 (the training scenario that shares cameras with S05) |
| "Not found" threshold 0.654, clustering threshold τ 0.75 | S02 |

- **Example:** the route of vehicle 420 through c018 → c020 → c021 → c022 → c025 → c027 was not taken from GT. It is the result of grouping the tracklets that our detector and tracker produced in each camera, using our Re-ID embeddings and the travel time prior. GT was used only to mark (✓) that all 7 sightings on that route are in fact vehicle 420.

---

## 2. Overall flow

```mermaid
flowchart TB
  subgraph IN["Dataset raw data (not labels)"]
    VID["Camera video vdo.avi"]
    ROI["Region of interest roi.jpg"]
    TS["Time offsets cam_timestamp"]
    CAL["calibration.txt (GPS homography)"]
  end
  subgraph GT["GT labels gt.txt (frame, cross-camera vehicle ID, box)"]
    GTT["S01, S03, S04 (training)"]
    GTV["S02 (validation)"]
    GTS["S05 (grading and query selection only)"]
  end
  subgraph PRE["Pre-built models and values (experiment phase)"]
    YOLO["YOLO26x (COCO pre-trained)"]
    REID["Re-ID: SigLIP2-B fine-tuned on S01, S03, S04"]
    THR["Threshold 0.654, τ 0.75 (set on S02)"]
    TP["Camera-pair travel time range (from S04 GT)"]
  end
  subgraph OFF["Offline indexing build_index.py (our inference)"]
    D["Detection"] --> T["Single-camera tracking BoT-SORT"] --> F["Track filter"] --> C["5 crops"] --> E["Tracklet embedding"]
    E --> CL["Cross-camera clustering"]
    E --> IDX[("index.npz + index.json")]
    CL --> IDX
    LBL["GT-matched label gt_id (for grading marks)"] --> IDX
  end
  subgraph ON["Online query app.py (our inference)"]
    Q["Query photo"] --> QE["Query embedding"] --> S["Sighting rank / vehicle candidate rank"] --> CF["User confirmation → time re-ranking"] --> OUT["Timeline, map, supporting frames"]
  end
  VID --> D
  ROI --> F
  TS --> T
  YOLO --> D
  REID --> E
  TP --> CL
  THR --> CL
  GTT --> REID
  GTT --> TP
  GTV --> THR
  GTS --> LBL
  T --> LBL
  IDX --> S
  REID --> QE
  TP --> CF
  THR --> S
  GTS -.->|"Query position for dataset vehicle picker"| Q
  CAL --> OUT
  classDef gt fill:#ffe0b2,stroke:#e65100
  classDef ours fill:#c8e6c9,stroke:#2e7d32
  classDef raw fill:#eeeeee,stroke:#616161
  classDef model fill:#bbdefb,stroke:#1565c0
  class GTT,GTV,GTS,LBL gt
  class D,T,F,C,E,CL,IDX,Q,QE,S,CF,OUT ours
  class VID,ROI,TS,CAL raw
  class YOLO,REID,THR,TP model
```

Color key: gray = dataset raw data (not labels), orange = GT labels and the stages that use GT, blue = pre-built models and values, green = inference by our pipeline.

---

## 3. Data sources

| Category | Data | Source | Used for |
|---|---|---|---|
| Dataset raw data | Camera video `vdo.avi` (1920×1080 etc., 10 fps) | CityFlowV2 | Detection, crops, supporting frames |
| Dataset raw data | `roi.jpg` (road-area mask) | CityFlowV2 | Track filter, camera positions on the map |
| Dataset raw data | `cam_timestamp/S05.txt` (per-camera start time) | CityFlowV2 | Synchronized time computation. All cameras are 0 in S05 |
| Dataset raw data | `calibration.txt` (GPS ↔ image homography) | CityFlowV2 | Camera positions drawn on the map (not used for any decision) |
| GT labels | `gt/gt.txt` (frame, vehicle ID, box) | CityFlowV2 | See the table in §1. The same vehicle has the same ID across cameras |
| External pre-training | YOLO26x weights (COCO) | Ultralytics | Detection |
| External pre-training | SigLIP2-B weights (WebLI) | Google (Hugging Face) | Starting point for Re-ID |
| Trained by us | `weights/ft_siglip2b_s134.pt` | Fine-tuned on 7,665 GT crops (184 vehicles) from S01, S03, S04; epoch selected on S02 | Tracklet and query embeddings |
| Computed by us | Camera-pair travel time ranges for 572 pairs + global time window of 148.8 s | S04 GT | Clustering, re-ranking after confirmation |
| Set by us | Threshold 0.654, τ 0.75 | S02 GT | "Not found", clustering |
| Our inference | Detections, tracks, tracklets, embeddings, clusters | Offline indexing | The entire search |
| Our inference + GT matching | Tracklet `gt_id` | Our tracklets matched against S05 GT boxes | ✓/✗ marks, dataset vehicle list |

The baseline results shipped with the dataset (`det/` detections, `mtsc/` single-camera tracking, `segm/`) are not used in the demo. Detection and tracking are both re-run by us.

---

## 4. Source of each screen element

| Screen element | Source | Description |
|---|---|---|
| Tracklet and vehicle counts in the header | Our inference | Aggregated from the indexing result |
| Dataset vehicle list | S05 GT + our inference | Lists only vehicles whose GT-linked tracklets (among ours) appear in 2 or more cameras |
| Query crop for a dataset pick | S05 GT (position) + raw video (pixels) | Picks the camera and frame with the largest GT box for that vehicle and crops it from the video |
| Uploaded query photo | User | No GT |
| Scores, ranks | Our inference | Cosine similarity between the query embedding and the tracklet/vehicle embeddings |
| Camera, time and track number of a sighting | Our inference | First and last frames of the track produced by our tracker, converted to synchronized time |
| Thumbnail | Our inference + raw video | Crop with the largest box in our track |
| Vehicle candidate (route) and its sightings | **Our inference** | Cluster of our tracklets grouped by appearance + travel time prior. Not grouped by GT vehicle ID |
| ✓ / ✗, `Correct (GT)`, `Ground-truth check` | S05 GT matching | Grading marks. No effect on search ranks |
| "Not found" | Our inference + threshold set on S02 | Top-1 sighting score < 0.654 |
| Re-ranking after confirmation (`Travel time`) | Our inference + travel time ranges computed from S04 GT | Whether a sighting is temporally compatible with the confirmed sighting |
| Green boxes in supporting frames | **Our tracker's boxes** | Not GT boxes |
| Timeline bars and route | Our inference | Only the bar color comes from GT matching |
| Camera positions on the map | Dataset raw data (`calibration.txt`, `roi.jpg`) | Approximate position obtained by converting the ROI center to GPS |
| Route arrows on the map | Our inference | Temporal order of the displayed sightings |

---

## 5. Offline indexing (`build_index.py` → `core.build_index`)

Run once per camera set. For the 19 S05 cameras × the first 1000 frames (100 s), it took 5 min 27 s.

### 5.1 Inputs
- Camera list and number of frames to process (`--scen S05 --max-frames 1000`, or `--cams`, `--videos`)
- For each camera: video, ROI mask, time offset, frame rate (10 fps), calibration
- Models: YOLO26x, `ft_siglip2b_s134`
- Training-scenario GT: S04 is used for S05. For computing travel time ranges
- Test-scenario GT: S05. For the `gt_id` labels; skipped if absent

### 5.2 Per-camera processing
| Stage | Processing | Key settings | Output |
|---|---|---|---|
| ① Detection | YOLO26x inference on frames 1–1000 in batches of 8 | Input 640, confidence 0.1 or higher, car/bus/truck only, fp16 | `[x, y, w, h, score, class]` per frame |
| ② Tracking | Detections fed to BoT-SORT in frame order | Ultralytics defaults (stage-1 matching 0.25, stage-2 matching 0.1, new track 0.25, lost tracks kept for 30 frames). The cameras are static, so camera motion compensation (GMC) and the tracker's internal Re-ID are disabled | `[frame, track id, x, y, w, h, score, class]` |
| ③ Filter | Whole tracks discarded | Fewer than 10 frames / bottom center of the box outside the ROI in half or more of the frames / range of box-center movement less than 0.75× the median box height (stationary or parked vehicles) | Remaining tracks = tracklets |
| ④ GT matching (for grading) | Per frame, Hungarian matching of tracklet boxes to GT boxes (IoU 0.3 or higher) → most frequent GT ID per tracklet | Accepted only if 50% or more of the frames within that ID's GT span match (at least 3 frames) | `gt_id` (GT vehicle ID, −1 if none) |
| ⑤ Crops | For each tracklet, 5 evenly spaced frames are selected, the video is read once more and the boxes are cropped | 5% box margin, longer side at most 320 px | 5 crops per tracklet |
| ⑥ Embedding | Crops fed to the Re-ID model | Resized to 256×256, fp16, L2 normalization | 768-dim vector per crop |
| ⑦ Tracklet embedding | Weighted average of the 5 vectors by box area, then L2-normalized again | Larger (closer) crops weighted more | 1 vector (768-dim) per tracklet |
| ⑧ Metadata | Camera, track number, start/end synchronized time, frame range, frame and box of the largest box, thumbnail (180×135), full box trajectory | Synchronized time = offset + (frame − 1) / fps | Tracklet information |
| ⑨ Camera position | ROI center pixel converted to GPS with the inverse of the calibration homography | For map display only | (latitude, longitude) per camera |

### 5.3 Cross-camera processing
1. **Travel time range computation:** for every case in S04 GT where the same vehicle appears in two cameras, the difference between the center times is computed. For each ordered camera pair, the minimum–maximum is stored (572 pairs). Pairs absent from the training data use the global time window of 148.8 s.
2. **Cross-camera clustering** (`arch_lib.cluster_tracklets`):
   - Candidate pairs: different cameras, embedding similarity 0.75 or higher, within the travel time range
   - Pairs are merged in descending order of similarity. Two groups are merged only if the average similarity over all pairs between them is 0.75 or higher and sightings in the same camera do not overlap in time
   - Only groups spanning 2 or more cameras are stored as "multi-camera vehicles"
   - The travel time prior is applied only to the pair that links two groups, not to every pair within a group

### 5.4 Output
| File | Contents | Size for S05_1000 |
|---|---|---|
| `index.npz` · `emb` | Tracklet embedding matrix | 634 × 768 (float32) |
| `index.npz` · `thumbs` | Representative tracklet thumbnails | 634 × 135 × 180 × 3 |
| `index.npz` · `rows` | Per-frame boxes of all tracklets `[tracklet index, frame, x, y, w, h]` | 86,500 rows |
| `index.json` · `config` | Scenario, cameras, number of frames, model, τ, creation time and elapsed time | – |
| `index.json` · `cameras` | Per-camera video path, offset, fps, GPS | 19 |
| `index.json` · `tracklets` | Per-tracklet metadata (§5.2 ⑧) and `gt_id` | 634 |
| `index.json` · `clusters` | List of tracklet indices for each multi-camera vehicle | 91 (37 MB in total) |

### 5.5 S05_1000 indexing results
- 19 cameras × 1000 frames = 19,000 frames → 634 tracklets (median 121 frames, 12.1 s per tracklet)
- Of the 634, 436 were linked to GT vehicles and 198 were not
  - GT labels only vehicles that pass through 2 or more cameras, so a vehicle that appears in only one camera has no GT to link to
  - Some are track fragments outside the GT-labeled spans
- 91 multi-camera vehicles (58 with 2 cameras, 21 with 3, 7 with 4, 2 with 5, 2 with 6, 1 with 7)
  - In 67 of the 91, all constituent sightings belong to the same GT vehicle
  - 240 tracklets belong to multi-camera vehicles, and 394 remain single tracklets
- The GT for the same span contains 118 vehicles, of which 98 appear in 2 or more cameras.

---

## 6. Online query (`app.py` → `core.Engine`)

```mermaid
sequenceDiagram
  participant U as User (browser)
  participant A as app.py
  participant E as core.Engine
  participant V as Raw video
  Note over A,E: At server start, load the index, Re-ID model, S04 travel time ranges and the S05-GT-based dataset vehicle list
  U->>A: Pick a dataset vehicle
  A->>V: Read the frame at the GT box position
  V-->>A: Query crop
  U->>A: Search
  A->>E: Query embedding (same Re-ID model)
  E-->>A: Sighting rank (cosine similarity with 634 tracklets)
  E-->>A: Vehicle candidate rank (similarity with mean embeddings of 485 groups)
  A-->>U: Result line, sighting table, vehicle candidate table, GT grading marks
  U->>A: Select a vehicle candidate rank
  A-->>U: Timeline and map of that route
  U->>A: Confirm a sighting
  A->>E: Re-rank by travel time check against the confirmed sighting
  A-->>U: Re-ranked table, suggested timeline and map
  U->>A: Request supporting frames
  A->>V: First, largest-box and last frames of the tracklet
  A-->>U: 3 frames with our tracker boxes drawn
```

### 6.1 At server start
1. `index.npz` and `index.json` are loaded. The box trajectory of each tracklet is organized, and the search-unit groups are built (91 multi-camera vehicles + 394 single tracklets = 485).
2. The travel time ranges are recomputed from S04 GT.
3. The Re-ID model (`ft_siglip2b_s134`) is loaded onto the GPU.
4. The dataset vehicle list is built.
   - Based on our tracklets, vehicles whose GT vehicle ID spans 2 or more cameras are selected.
   - For each vehicle, the camera and frame with the largest box in S05 GT are located in advance.
   - For S05_1000, 96 vehicles are listed.

### 6.2 Query input
- **Dataset pick:**
  - The corresponding frame of the raw video is read at the GT box position of the selected vehicle, cropped in the same way as in indexing (5% margin, longer side 320 px) and placed in the photo field.
  - The query camera and the GT vehicle ID are stored.
  - GT boxes are drawn larger than the vehicle body (about 2× the area, `../experiments/REPORT.md` §1.2), so the query crop contains more background than the gallery crops.
- **Photo upload:** the camera and GT are unknown, so the search runs without exclusion or grading.

### 6.3 Search (`Search`)
1. **Query embedding:** the query crop (1 image) is converted into a 768-dim vector with the same Re-ID model and preprocessing as in indexing. It is exchanged with the browser as PNG (lossless).
2. **Sighting rank:**
   - The tracklet embedding matrix (634 × 768) is multiplied by the query vector to obtain cosine similarities.
   - For a dataset query with the exclusion option enabled, the tracklets of the query camera are removed.
   - Results are sorted by score, and the top K are shown.
3. **Vehicle candidate rank:**
   - For each of the 485 groups, the constituent tracklet embeddings are averaged and normalized, and the similarity to the query is computed. Tracklets of the query camera are removed beforehand.
   - Because views from multiple cameras are averaged, this often matches a single-image query better.
4. **"Not found" decision:** shown when the top-1 sighting score is below the threshold (default 0.654).
5. **GT grading marks (dataset queries only):**
   - The `gt_id` of each sighting and vehicle candidate is compared with the GT vehicle ID of the query, and ✓/✗ is attached.
   - In `Ground-truth check`, "the cameras where the vehicle appeared" are the cameras of those of our tracklets that are linked to that GT ID. Cameras missed by our tracker are not included.
6. Query embedding and search computation take 45 ms on average, or about 1 s including the web round trip.

### 6.4 Vehicle candidate selection → route
The constituent tracklets of the selected vehicle candidate are sorted by start time and drawn on the timeline and map. The route shows the offline clustering result as-is; it is not recomputed at query time.

### 6.5 Sighting confirmation → time re-ranking
1. The user selects one rank in tab 1 as the confirmed sighting (reference).
2. Over all sightings, not only the top K, the travel time between the reference sighting and each sighting is checked against the ranges computed from S04. Sightings that pass keep their score order; sightings that fail are moved to the end.
3. The suggested timeline consists of the reference sighting plus, for each camera, one "highest-scoring sighting that is time-consistent with the reference and above the threshold". Whether the candidates are time-consistent with each other is not checked.
4. The user can add and remove sightings with the checkboxes and redraw.

### 6.6 Supporting frames, timeline and map
- **Supporting frames:** the first, largest-box and last frames are selected from the box trajectory of the tracklet (`rows`); the raw video is read at those frames, and **our tracker's boxes** are drawn.
- **Timeline:** the start–end synchronized time of each selected sighting is drawn as a per-camera bar. The color shows the GT matching result.
- **Map:** numbers and arrows are drawn over the camera positions (§5.2 ⑨) in sighting order. Distance and speed are not used in any computation.

---

## 7. Common points of confusion
- **Are the multi-camera tracking results (routes) GT?** No. GT also contains vehicle IDs spanning multiple cameras, but the routes in the demo do not use them; they are produced by our pipeline. GT is used only to grade whether a route is correct.
- **Was our model trained on S05 GT?** No. Re-ID was trained on S01, S03, S04, the travel time ranges were computed from S04, and the thresholds were set on S02. However, S04 and S05 use the same cameras (with different time periods and vehicles), so some adaptation effect to those cameras may be mixed into the performance (`../experiments/REPORT.md` §1.1).
- **Are the boxes in the supporting frames GT?** No. They are our tracker's boxes. GT boxes are used only to crop the query when a dataset vehicle is picked.
- **What about video without GT (S06, arbitrary video)?** Search works the same way. The dataset vehicle list and the ✓/✗ marks disappear. Travel time ranges are also unavailable without a training scenario, so grouping uses appearance only and no re-ranking is performed.
- **What is the score a similarity between?** The cosine similarity between the embedding of the query crop (1 image) and either the weighted-average embedding of the 5 tracklet crops (sighting) or the mean embedding of several tracklets (vehicle candidate).

---

## 8. Adding new CCTV video to the demo

### 8.1 Required preparation (by purpose)
Search itself works without any labeling. Only the steps below that the intended purpose requires need to be done.

| Step | Task | Format | If missing | Purpose |
|---|---|---|---|---|
| 0. Required (not labels) | Per-camera video, frame rate | Video file | Indexing impossible | Detection, tracking, crops |
| 0. Required (not labels) | **Per-camera start time on a common clock** | 1 value in seconds per camera | Cross-camera time comparison becomes meaningless, so the timeline and travel time prior cannot be used | Synchronized time |
| 1. Recommended metadata | **ROI mask**: black-and-white image with only the road area in white | `roi.jpg` of the same size as the video | Tracks in parking lots, on sidewalks and at the frame edges remain in the gallery | Track filter |
| 1. Recommended metadata | **calibration**: correspondence between 4 or more points on the road in the video and their GPS coordinates on the map → homography | `calibration.txt` (`Homography matrix: a b c;d e f;g h i`, GPS → image direction) | Cameras are not shown on the map | Map |
| 2. Labels for travel time ranges | A **cross-camera ID** assigned to vehicles that pass through multiple cameras in a training span, with their per-camera appearance spans recorded | GT file. Computable from only the first and last frames per camera, even without per-frame boxes | Clustering by appearance only, without the travel time prior. Re-ranking after confirmation also does not work | Clustering, re-ranking after confirmation |
| 3. GT for evaluation and tuning | **Per-frame boxes + cross-camera ID** for vehicles that pass through multiple cameras in a test span | CityFlow `gt/gt.txt` (`frame,id,x,y,w,h,1,-1,-1,-1`, frames start at 1) | No ✓/✗, dataset vehicle picker, performance figures or threshold re-tuning | Grading, re-tuning of threshold 0.654 and τ 0.75 |
| 4. For Re-ID retraining | Labels in the same format as 3, added for a training span | Same format → crop extraction | Existing model (trained on CityFlow) used as-is | Fine-tuning for a new environment (night, vehicle types of other regions, different resolution) |

- **Scale reference:** the Re-ID fine-tuning in this project used 184 vehicles and 7,665 crops (at most 10 per track). The travel time ranges were computed from 71 vehicles in S04; the ranges came out narrow, and some correct routes fell outside them (§5.3). More vehicles are preferable where available.
- **Evaluation and training data are split into different time periods.** As in this split, the training, validation and test spans do not overlap.
- **Reducing the labeling effort:**
  1. Export our detection and tracking results (`rows` in the index) as a draft.
  2. Correct the boxes and single-camera IDs in a tool such as CVAT. With inter-frame interpolation, only key frames need to be corrected.
  3. The effort of assigning cross-camera IDs can be reduced by finding candidates with the search and confirmation features of the demo and having a person finalize them.
  4. As in CityFlow, labeling **only vehicles that pass through 2 or more cameras** is sufficient for the purposes above.

### 8.2 Offline indexing procedure

**Method A. Index directly from video files only (no labels needed; works with the current code as-is)**
```bash
cd poc-v2
.venv/bin/python build_index.py --videos /data/new/camA.mp4 /data/new/camB.mp4 \
    --offsets 0 12.5 --fps 10 --max-frames 3000 --out index/new_site
.venv/bin/python app.py --index index/new_site --port 7861
```
- Camera names become `filename_index` (e.g., `camA_0`). `--offsets` gives the start time (in seconds) of each video on the common clock.
- Verified by linking 2 S05 videos under different file names. Indexing 300 frames took 25 s, and search, vehicle candidates, supporting frames and the timeline worked.
- Features unavailable with this method:
  - ROI filter (the stationary-vehicle filter still works)
  - Map (a "no camera positions" message is shown)
  - Travel time prior (clustering uses appearance only; re-ranking after confirmation keeps the order)
  - ✓/✗ and the dataset vehicle list
- `--fps` applies the same value to all videos. If the fps differs between cameras, use Method B or convert the videos to the same fps.

**Method B. Register in the same dataset format as CityFlow (recommended; uses ROI, calibration and GT)**
1. Create the same folder structure as CityFlow under a new scenario name (e.g., `S07`).
   ```text
   dataset/AICity22_Track1_MTMC_Tracking/
     cam_timestamp/S07.txt          # per-camera start time (s) in the form "c101 0.0"
     train|validation|test/S07/
       c101/vdo.avi                 # video (required)
       c101/roi.jpg                 # ROI mask (required by the current code)
       c101/calibration.txt         # optional: map
       c101/gt/gt.txt               # optional: grading and evaluation (step 3 in 8.1)
       c102/...
   ```
2. Register the new scenario in `poc-v2/common.py`. The changes required in the current code are as follows.
   - Add the folder location to `SPLIT_OF`, e.g., `"S07": "test"`
   - `cam_fps()` is fixed at 10 fps to match CityFlow; modify it to return the fps of the new scenario
   - To use travel time ranges, create a training scenario for the same cameras (e.g., `S08`, including the step 2 labels from 8.1) in the same way, and add `"S07": ["S08"]` to `TRAIN_FOR`
3. Indexing and evaluation:
   ```bash
   .venv/bin/python build_index.py --scen S07 --max-frames 3000 --out index/S07
   .venv/bin/python evaluate_index.py --index index/S07     # when gt.txt exists
   .venv/bin/python app.py --index index/S07
   ```
   - `evaluate_index.py` runs every GT vehicle as a query through the same code path as the demo and prints R1, camera recall, the "Not found" error rate and the score distribution. On S05_1000, R1 was 0.750 and camera recall@10 was 0.845.
4. If GT is available, these results are used to re-tune the "Not found" threshold (0.654) and the clustering threshold (τ 0.75, `--tau`) for the new data. The existing values were set on CityFlow S02.

### 8.3 Merging with the existing S05 index
Not currently supported.
- `build_index.py` accepts only one scenario (`--scen`) or one video list (`--videos`) at a time.
- `app.py` serves only one index.
- For now, the indexes must be built separately and the apps launched separately on different ports (`--index ... --port 7861`).

Merging them requires the following conditions and work.
- Both indexes must be built with **the same Re-ID model**. Embeddings from different models cannot be compared.
- All cameras must use **the same absolute clock** (actual date and time). Only then are sightings from different locations kept apart in time.
- Camera pairs without training data fall back to the global time window (148.8 s). To prevent cameras at locations that are not actually connected from being grouped together, a rule that forbids linking camera pairs at different locations is needed.
- The implementation would be an index merge tool: concatenate the embeddings, thumbnails, box trajectories and tracklet information, combine the camera information, and re-run only the cross-camera clustering. Detection, tracking and embedding do not need to be redone.
