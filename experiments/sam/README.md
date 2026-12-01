# SAM3 / SAM3.1 proof of concept

This experiment tests whether the SAM3 family (Meta's text-promptable segment-and-track models) is useful for the vehicle search system. Five tests answer four questions:

| Question | Test |
|---|---|
| Can SAM3 or SAM3.1 replace the detector and tracker (YOLO26x + ByteTrack) on CityFlowV2 videos? | 1. Detection and tracking on one clip |
| Can long videos be processed with bounded memory? | 2. Long videos in chunks |
| Is a sighting gallery built from SAM3.1 tracks as good for photo search as one built from YOLO tracks? | 3. Photo search over a SAM3.1 gallery |
| Can SAM3.1 add pixel masks and attribute search to the demo? | 4. Mask of a confirmed sighting, 5. Attribute prompts |

---

## 1. Summary

| Test | Result |
|---|---|
| 1. One clip (S02 c009, 300 frames, 47 GT vehicles) | SAM3.1 with 32 objects matches YOLO on the first 90 frames (recall 0.996 vs 0.958) but falls to recall 0.764 / IDF1 0.724 over 300 frames (YOLO 0.944 / 0.948), because it tracks at most 32 objects at a time. It runs at 2.4 fps against 78 fps for YOLO and needs 19.5 GiB of GPU memory. SAM3 (3.0) has no object cap but runs at 0.6 fps and ran out of memory after 103 frames. |
| 2. Long video (S02 c009, 1110 frames) | 300-frame chunks, each in its own process, keep memory bounded. Linking the tracks of consecutive chunks by IoU raises IDF1 from 0.615 to 0.801, still below YOLO + ByteTrack (0.965). |
| 3. Photo search (S05, 19 cameras × 300 frames, 41 queries, same generic embedding for both galleries) | SAM3.1 gallery: R1 0.488, camera recall@10 0.490. YOLO gallery: R1 0.585, camera recall@10 0.717. SAM3.1 ran out of memory on 7 cameras and stopped with an internal error on 2 cameras, so it processed only 81 % of the frames, and still needed 20 times the tracking time (about 24 times per processed frame). |
| 4. Mask of a confirmed sighting (6 vehicles) | A point prompt on one YOLO sighting gives a mask on every frame of the sighting, at 4.3 fps and 7–8 GiB. For five vehicles the mask box matched the GT as well as the YOLO box did (mean IoU 0.44–0.55 against padded GT boxes, IoU ≥ 0.3 on every frame). For the largest, closest vehicle, the mask shrank to the lower part of the vehicle. The mask never moved to another vehicle. |
| 5. Attribute prompts ("red car", "white car") | Most returned vehicles have the requested colour (4 of 6 clearly red; 18 of 24 white), but silver and grey vehicles were returned for "white car", and two "objects" were not single vehicles. |

**Conclusion.** SAM3 and SAM3.1 are not suitable as the main detector and tracker, nor as the source of the search gallery. SAM3.1 is suitable for two optional demo features: the pixel mask of a sighting the user has confirmed, and text prompts as a coarse attribute filter.

- **Main pipeline:** keep YOLO26x + ByteTrack for detection and tracking.
- **Demo option 1:** pixel mask of a confirmed sighting, computed on request with SAM3.1 point prompts (about 25 s for a 10-s sighting).
- **Demo option 2:** text prompts as an optional attribute filter whose results the user checks.


---

## 2. Setup

### 2.1 Hardware and software
| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU, 24 GB (23.9 GiB usable), driver 621.14 |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (24 threads) / 32 GB, Windows 11 + WSL2 (Linux 6.18) |
| Environment | uv project in this directory (`pyproject.toml`, `uv.lock`): Python 3.12, NumPy 1.26.4 (OpenBLAS; sam3 requires `numpy<2`), torch 2.10.0 + CUDA 12.8, torchvision 0.25.0, ultralytics 8.4.199, transformers 5.22.1 |
| SAM | `sam3` package at commit `f1647e8`; weights `facebook/sam3` (SAM3) and `facebook/sam3.1` (SAM3.1 multiplex) from Hugging Face (access approval required) |
| Reference detector and tracker | YOLO26x (COCO, input 640, fp16, car / bus / truck, score ≥ 0.1) + ByteTrack (ultralytics defaults) |
| Embedding (Test 3) | `google/siglip2-base-patch16-256`, generic image embedding without Re-ID training |

### 2.2 Data and metrics
- **Data:** CityFlowV2 (AI City Challenge 2022, Track 1), 10 fps, 1920 × 1080
  - S02 c009 (validation scenario): a busy road with parked vehicles; Tests 1, 2, 4 and 5
  - S05, all 19 cameras (validation scenario): Test 3
  - S06 c041 (test scenario, GT not used): Test 5
- **Tracking metrics:** recall, IDF1, IDP, IDR, ID switches and predicted IDs per GT track, computed with `motmetrics` against the GT at IoU ≥ 0.3.
  - The GT annotates only vehicles that appear in two or more cameras. Predictions that overlap no GT box are therefore removed before evaluation ("GT-masked"), so that unannotated vehicles are not counted as false positives.
  - GT boxes are drawn with a margin (about twice the area of a tight box), hence the IoU threshold of 0.3. A perfect tight box reaches an IoU of only about 0.5 against such a GT box.
- **Speed:** frames per second of the propagation stage after the prompt (SAM), or of decoding + detection + tracking after a 30-frame warm-up (YOLO). Model loading and the first prompt are reported separately.

### 2.3 SAM settings
These settings keep memory bounded and are used in every test unless stated otherwise:
- Frames are written to a JPEG folder and read from there; the sam3 video loader otherwise decodes a whole video into float32 in RAM.
- `offload_video_to_cpu=True` at session start and `evict_cached_frame_outputs=True` during propagation.
- SAM3.1: `max_num_objects=32` and `batched_grounding_batch_size=2`. The default (16 objects, batch 4) is compared in Test 1.
- Boxes are computed from the **largest connected component** of each mask (`common.mask_to_box_largest_cc`), because the boxes returned by SAM3.1 include stray mask pixels (Test 1).
- The CUDA memory of each process is capped at 85 % of the GPU (`common.gpu_guard`). Running out of memory then raises an error inside PyTorch instead of spilling into shared system memory. Every SAM run records how many frames it completed before such an error.
- **Two run-time workarounds** for sam3 commit `f1647e8`, implemented in this directory instead of patching the installed package:
  - `start_session` always passes `offload_state_to_cpu` to the model's `init_state`, which SAM3.1 does not accept; `sam_utils.build_sam` drops the argument.
  - SAM3.1 propagates a point-prompted object only on frames that already hold outputs of an earlier text-prompted propagation. For point prompts without text (Test 4), the session's frame cache is initialised with empty entries first (`sighting_mask.prime_frame_cache`, an internal field of the session state).

### 2.4 Measurement conditions
- Jobs ran one at a time with no other GPU process. GPU clock, power, clock event reasons and temperature were logged every 5 s.
- During the SAM runs, the median SM clock was 1.53–1.72 GHz, the median power draw 102–115 W and the peak temperature 80–88 °C.
- Thermal slowdown was active for 7 % of the Test 4 run and 21 % of the 300-frame SAM3 run, and never otherwise.
- YOLO runs at 20–40 % GPU utilization (decoding and tracking on the CPU).

---

## 3. Test 1: Detection and tracking on one clip

S02 c009, frames 1–90 (17 GT vehicles) and 1–300 (47 GT vehicles), prompt "car".

| Method | 1–90 recall / IDF1 | 1–300 recall / IDF1 | 1–300 IDP / IDR | Speed | Peak GPU memory | Peak RAM |
|---|---|---|---|---|---|---|
| SAM3 (3.0) | 0.993 / 0.996 | out of memory after frame 103 | – | 0.61 fps | 18.1 GiB (90 frames), 19.5 GiB at the failure | 8.1 GiB |
| SAM3.1, 16 objects, batch 4 (default) | 0.640 / 0.776 | 0.631 / 0.534 | 0.691 / 0.436 | 3.15 fps | 15.3 GiB | 7.7 GiB |
| SAM3.1, 32 objects, batch 2 | 0.996 / 0.994 | 0.764 / 0.724 | 0.834 / 0.639 | 2.42 fps | 19.5 GiB | 9.2 GiB |
| **YOLO26x (640) + ByteTrack** | 0.958 / 0.976 | **0.944 / 0.948** | 0.963 / 0.933 | **77.7 fps** | 0.5 GiB | – |

- **Model loading:** 13–20 s for SAM, plus 2–17 s for the first text prompt. YOLO: 49 fps when the warm-up frames and model loading are included.
- **Reference:** the accuracy figures equal those measured on the same clip with an earlier environment, and the SAM speeds are within 20 % of the earlier ones. YOLO is faster than the earlier measurement (47.5 fps) because frames are now detected in batches of 8 instead of one at a time.

![Recall and speed](results/figures/clip_accuracy_speed.png)

*Figure 1. Recall over the first 90 and the first 300 frames (left) and processing speed on a log scale (right).*

![Vehicles in view and objects tracked per frame](results/figures/clip_objects_per_frame.png)

*Figure 2. Number of YOLO tracks with a box and of SAM3.1 objects with a mask in each frame, with the object caps of the two SAM3.1 settings. The GT line counts only annotated vehicles (those seen by two or more cameras), not parked vehicles.*

![GPU memory per frame](results/figures/clip_vram.png)

*Figure 3. Allocated GPU memory after each propagated frame (steady state between frames). The peak inside a frame, given in the legend, is several GiB higher.*

**Observations**
- **The SAM3.1 object cap limits recall.** Detection is complete as long as fewer vehicles than the cap are in view: 1–90 frames, recall 0.996 with 32 objects. Once the cap is reached, vehicles that enter later are not tracked: 37 IDs in 300 frames with 32 objects, 17 with 16 objects. IDR falls to 0.639 and 0.436 (Figure 1).
- **The cap is spent on background vehicles** (Figure 2).
  - SAM3.1 with 32 objects keeps 16–31 objects with a mask per frame (mean 25.8), more than the 12–24 tracks of YOLO + ByteTrack (mean 18.1). It also keeps masks on distant and parked vehicles in the background (examples in Figure 8).
  - With 16 objects it stays at 9–16 objects per frame (mean 13.3).
  - In both settings much of the budget goes to vehicles that do not move, so moving vehicles that enter later are missed.
- **Memory**
  - SAM3.1 memory grows in steps every 16 frames and reaches 19.5 GiB at its peak with 32 objects, close to the 20.3 GiB cap.
  - SAM3 keeps a separate tracking state per object: its steady memory grows by about 34 MiB per frame, and the transient peak inside a frame adds about 8 GiB. It ran out of memory after 103 frames, so it can only run in chunks of about 100 frames or fewer.
- **SAM3.1's own boxes must not be used.** Its boxes include stray mask pixels: recall 0.367 (1–300) against 0.764 with largest-component boxes. SAM3's own boxes are accurate (0.978 against 0.993).
- **Speed:** SAM3.1 is 25–32 times slower than YOLO + ByteTrack, SAM3 about 130 times.

---

## 4. Test 2: Long videos in chunks

S02 c009, frames 1–1110 (73 GT vehicles, 14 of them visible across a chunk start). SAM3.1 (32 objects, batch 2) runs on 300-frame chunks with a 30-frame overlap: 4 chunks, each in its own process. The tracks of consecutive chunks are linked by Hungarian matching on the mean IoU over the overlap (≥ 0.5); each track is cut at the middle of the overlap.

| Method | IDF1 | IDP | IDR | Recall | ID switches | Predicted IDs per GT track | IDs |
|---|---|---|---|---|---|---|---|
| New IDs in every chunk | 0.615 | 0.668 | 0.570 | 0.853 | 15 | 1.25 | 127 |
| **Linked by IoU over the overlap** (39 links) | **0.801** | 0.870 | 0.743 | 0.853 | 6 | 1.10 | 88 |
| YOLO26x + ByteTrack, whole video | 0.965 | 0.972 | 0.958 | 0.967 | 12 | 1.08 | 183 |

| Chunk | Frames | Recall / IDF1 | Speed | Peak GPU memory | Model loading + first prompt |
|---|---|---|---|---|---|
| 1 | 1–300 | 0.764 / 0.724 | 2.32 fps | 19.5 GiB | 15.3 s + 4.2 s |
| 2 | 271–570 | 0.729 / 0.782 | 2.40 fps | 19.0 GiB | 14.6 s + 3.1 s |
| 3 | 541–840 | 0.999 / 0.987 | 3.30 fps | 14.2 GiB | 14.4 s + 3.1 s |
| 4 | 811–1110 | 0.983 / 0.991 | 2.74 fps | 18.0 GiB | 13.9 s + 2.6 s |

![Chunked SAM3.1 against YOLO + ByteTrack](results/figures/chunks_metrics.png)

*Figure 4. Identity and detection scores over frames 1–1110 for chunked SAM3.1 with and without IoU linking, and for YOLO26x + ByteTrack on the whole video.*

- **Memory stays bounded.** Running each chunk in its own process keeps GPU memory within one chunk's need, whatever the video length. Most ID breaks at chunk boundaries are resolved by the IoU links.
- **The object cap remains.** Recall depends on how many vehicles are in view per chunk: 0.73–0.76 in the busy first half, 0.98–1.00 in the second half.
- **Fixed cost per chunk:** about 18 s of model loading and first prompt, 14–19 % of the chunk's propagation time.

---

## 5. Test 3: Photo search over a SAM3.1 gallery

**Setup**
- **Data:** S05, all 19 cameras, frames 1–300 of each.
- **Two galleries, built in the same way after tracking:**
  - A: YOLO26x + ByteTrack
  - D: SAM3.1 with prompt "car", 32 objects, one process per camera
  - Common steps: tracklet filter (≥ 10 frames, inside the ROI, not parked) → 5 crops per tracklet → SigLIP2-B embedding → box-area weighted mean.
- **Queries:** the 41 GT vehicles seen by two or more cameras in these frames. Each query is the crop of the vehicle's largest GT box; its own camera is excluded from the search. 19 queries have one other camera, 22 have two to four.
- **Embedding:** the generic SigLIP2-B is not trained for Re-ID, so absolute accuracies are low for both galleries. Only the comparison between A and D is meaningful.

| Gallery | Sightings | Linked to a GT vehicle | R1 | R5 | Camera recall@10 | Coverage | Tracking time (19 × 300 frames) | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| **A: YOLO26x + ByteTrack** | 221 | 63 % | **0.585** | **0.732** | **0.717** | **1.000** | **86 s** (66 fps) | 0.6 GiB |
| D: SAM3.1 | 198 | 44 % | 0.488 | 0.585 | 0.490 | 0.640 | 1697 s for 4,600 of the 5,700 frames (2.7 fps) + 15 s model loading per camera | 19.6 GiB |

- **Camera recall@10:** share of the query vehicle's other cameras that are found by a correct sighting among the top 10.
- **Coverage:** share of those cameras that hold any correct sighting in the gallery, an upper bound set by detection and tracking.
- **Embedding time:** 26 s (A) and 21 s (D).

![Photo search and SAM3.1 per camera](results/figures/gallery_search.png)

*Figure 5. Left: search metrics of the two galleries over the 41 queries. Right: frames tracked by SAM3.1 on each S05 camera before it completed, ran out of GPU memory or stopped with an internal error.*

**SAM3.1 per camera** (recall / IDF1 against the GT over frames 1–300, so missing frames count as misses):

| Outcome | Cameras | Frames completed | Recall / IDF1 |
|---|---|---|---|
| Completed 300 frames | c010, c016, c017, c018, c019, c021, c026, c033, c035, c036 | 300 | 0.81–1.00 / 0.54–1.00 |
| Out of memory | c020, c023, c024, c025, c027, c028, c029 | 128–256 | 0.26–1.00 / 0.41–0.99 |
| Internal sam3 error (`RuntimeError: No points are provided; please add points first`) | c022, c034 | 64, 96 | 0.11–0.14 / 0.21–0.24 |

**Findings**
- **D is below A on every search metric**, at about 20 times the tracking time for 81 % of the frames (about 24 times per processed frame).
- **The main cause is coverage:** the SAM3.1 gallery holds a correct sighting for only 64 % of the cameras the query vehicles passed, against 100 % for YOLO. The losses come from three sources:
  - the object cap in busy views;
  - running out of memory on 7 of 19 cameras. With 32 objects, 300-frame chunks do not fit in 20 GiB in busy views, although they fitted on S02 c009 in Test 1.
  - an internal error of sam3 commit `f1647e8` that stopped the propagation on 2 cameras.
- **Shorter chunks would avoid the memory failures:** every camera that ran out of memory had completed at least 128 frames. They would also roughly double the share of time spent on model loading and prompts (Test 2).

---

## 6. Test 4: Mask of a confirmed sighting

**Use case:** the user confirms a sighting in the demo, and the demo shows the vehicle's pixel mask over that sighting.

**Setup**
- **Vehicles:** six GT vehicles of S02 c009 (frames 1–300) with a YOLO26x + ByteTrack tracklet of at least 60 frames, chosen to span the range of box sizes. The tracklet stands for the confirmed sighting.
- **Prompt:** on the first tracklet frame whose box has at least 25 % of the tracklet's largest box area, two positive points are placed on the vehicle: the box centre and a point at 70 % of the box height. No text prompt is used.
- **Propagation:** SAM3.1 propagates the object to the end of the tracklet.

| Vehicle | Median box (px) | Frames | Frames with a mask | Mask box vs GT: mean IoU / share ≥ 0.3 | YOLO box vs GT: mean IoU / share ≥ 0.3 | Mask box vs YOLO box | Propagation | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| 106 | 32 × 25 | 142 | 142 | 0.436 / 1.00 | 0.471 / 1.00 | 0.91 | 33 s (4.4 fps) | 7.2 GiB |
| 111 | 48 × 34 | 97 | 97 | 0.550 / 1.00 | 0.413 / 1.00 | 0.73 | 22 s (4.4 fps) | 6.8 GiB |
| 99 | 52 × 36 | 121 | 121 | 0.521 / 1.00 | 0.440 / 1.00 | 0.83 | 28 s (4.3 fps) | 7.0 GiB |
| 96 | 57 × 38 | 106 | 106 | 0.488 / 1.00 | 0.411 / 0.90 | 0.78 | 25 s (4.3 fps) | 6.9 GiB |
| 98 | 66 × 46 | 93 | 93 | 0.497 / 1.00 | 0.420 / 0.98 | 0.81 | 22 s (4.3 fps) | 6.8 GiB |
| 146 | 183 × 174 | 225 | 225 | 0.206 / 0.02 | 0.658 / 1.00 | 0.31 | 53 s (4.2 fps) | 8.0 GiB |
| **Mean** | | | **100 %** | **0.450 / 0.84** | 0.469 / 0.98 | 0.73 | 4.3 fps | – |

IoU values are computed over the frames on which the vehicle has a GT box. The prompt itself took 0.4–3.0 s.

![Masks of confirmed sightings](results/figures/sighting_mask_S02_c009.png)

*Figure 6. Smallest (top) and largest (bottom) selected vehicle at the prompt frame, the middle frame and the last frame: SAM3.1 mask (green), GT box (white), YOLO tracklet box (blue).*

![Mask box IoU per frame](results/figures/sighting_mask_iou.png)

*Figure 7. The same mask boxes compared with two references, per frame after the prompt. Left: the YOLO tracklet box, available in the demo for every confirmed sighting. Right: the GT box, for validation only (frames with a GT box). Shown for two of the five correctly followed vehicles (grey: vehicle 106, the smallest, and vehicle 98, which settles after a few frames) and for the largest vehicle (orange). The values of all six vehicles are summarised below.*

**Findings**
- **For small and medium vehicles the mask follows the vehicle on every frame**, with box accuracy close to or better than the YOLO box (mean IoU 0.44–0.55 vs 0.41–0.47). GT boxes are padded, so an IoU of about 0.5 is the level of a tight box.
- **The mask never moved to another vehicle** (0 frames with the mask on a different GT vehicle).
- **Failure case:** for the largest vehicle, which approaches the camera, the mask shrank from the whole vehicle to its lower part within about 10 frames of the prompt (Figure 6, bottom row; Figure 7). Repeated point prompts on later frames may prevent this; not tested.
- **The failure can be detected without GT** (Figure 7, left). The IoU between the mask box and the tracklet box is computed on every frame.
  - For the five vehicles followed correctly, its median is 0.86–0.91. It falls below 0.5 only on up to 9 frames right after the prompt (0–9 % of the frames), while the mask settles.
  - For the largest vehicle it stays at about 0.3 (98 % of the frames below 0.5).
  - A rule such as "below 0.5 for more than 10 consecutive frames" therefore separates the two cases here. It can flag a mask for re-prompting or hide it in the demo.
- **Cost:** one object needs only 7–8 GiB, so the mask can run next to the demo's other models. A 10-s sighting (100 frames) takes about 25 s plus 15 s of model loading, if the model is not kept in memory.

---

## 7. Test 5: Attribute prompts

SAM3.1 text prompts with a colour on 300 frames:
- "red car" on S06 c041: 6 objects, 4.0 fps, 10.2 GiB
- "white car" on S02 c009: 24 objects, 3.3 fps, 14.2 GiB

The GT has no colour labels, so the returned objects were inspected visually on crops of their largest box.

![Objects returned for "red car"](results/figures/prompt_S06_c041_1_300_red-car_objects.png)

![Objects returned for "white car"](results/figures/prompt_S02_c009_1_300_white-car_objects.png)

*Figure 8. Every object returned for "red car" (top, S06 c041) and "white car" (bottom, S02 c009) at its largest box, with object ID, mean score and number of frames.*

| Prompt | Objects | Matching the colour | Not matching |
|---|---|---|---|
| "red car" | 6 | 4 clearly red (#0, #2, #3, #4) | 2 small, blurred dark vehicles (#1 possibly dark red, #5) |
| "white car" | 24 | 18 white vehicles (cars, SUVs, pick-ups) | 4 silver or grey vehicles (#2, #6, #7, #19); 2 boxes not on a single vehicle (#0 a road section, #1 a box covering a large part of the view) |

- **Precision:** the colour prompt mostly returns vehicles of that colour, but light colours are confused (white vs silver).
- **Recall:** unknown without colour labels.
- **Invalid scores:** five short-lived objects of the "white car" run (3–13 frames) carry negative values in sam3's score field and should be discarded.
- **Use:** text prompts are usable as a coarse attribute filter that the user checks, not as a reliable attribute search.

---

## 8. Cost of processing the whole dataset

CityFlowV2 has about 129,000 frames (3.58 h at 10 fps).

| Method | Processing time | Constraints |
|---|---|---|
| YOLO26x + ByteTrack | about 30 min (66–78 fps) | 0.5 GiB of GPU memory |
| SAM3.1, 32 objects | With 300-frame chunks (30-frame overlap): 14–16 h of propagation (2.4–2.8 fps) plus about 2.4 h of model loading and prompts. With the 128-frame chunks needed to avoid the memory failures of Test 3: 17–19 h plus about 6.6 h | Recall limited by the object cap |
| SAM3 (3.0) | 59–68 h of propagation (0.53–0.61 fps), plus the overlap and model loading of chunks | Chunks of about 100 frames or fewer |

![Processing time for the whole dataset](results/figures/dataset_cost.png)

*Figure 9. Estimated processing time for all CityFlowV2 frames: mean of the range given in the table.*

The SAM3.1 range uses the propagation speed only, since the prompt is counted with the model loading: 2.4 fps in Test 1 and 2.8 fps pooled over the 19 runs of Test 3. The pooled value includes the batches lost by the nine runs that stopped early; the ten complete runs alone reached 3.2 fps.

---

## 9. Conclusions

1. **Detector and tracker:** not suitable.
   - SAM3.1 tracks at most 32 objects at a time, so recall drops in busy views (0.764 vs 0.944 for YOLO on 300 frames).
   - It is 25–32 times slower than YOLO + ByteTrack and needs about 20 GiB of GPU memory.
   - 300-frame chunks ran out of memory on 7 of 19 S05 cameras, and the sam3 commit used here stopped with an internal error on 2 cameras.
   - SAM3 is accurate on short clips but about 130 times slower than YOLO and limited to clips of about 100 frames.
2. **Long videos:** chunking with one process per chunk and IoU linking works (IDF1 0.801) but stays below YOLO + ByteTrack (0.965).
3. **Search gallery:** a SAM3.1 gallery finds fewer of the query vehicles' cameras than a YOLO gallery (camera recall@10 0.490 vs 0.717) at 20 times the tracking time for 81 % of the frames.
4. **Mask of a confirmed sighting (recommended demo option).**
   - A SAM3.1 point prompt on the confirmed YOLO sighting gives a mask on every frame, at 4.3 fps and 7–8 GiB.
   - It works well for small and medium vehicles; large vehicles close to the camera need a check (mask shrinkage).
   - Settings: one object per session, points at the box centre and at 70 % of the box height on a frame where the vehicle is not cut by the image border, forward propagation, the frame-cache workaround of §2.3.
5. **Attribute prompts (optional demo filter):** useful as a coarse filter, combined with Re-ID ranking and user checking. Not precise enough to stand alone (white vs silver).
6. **Settings whenever SAM is used:**
   - JPEG frame folders, `offload_video_to_cpu`, `evict_cached_frame_outputs`
   - Largest-component boxes
   - SAM3.1 with 32 objects and batch 2; chunks of at most about 128 frames in busy views
   - One process per chunk, and a CUDA memory cap

---

## 10. Limitations
- **Few clips:** Tests 1, 2, 4 and 5 use one camera clip each (S02 c009; S06 c041 for "red car"). Test 4 covers six vehicles.
- **Small query set and untrained embedding (Test 3):** 41 queries over the first 300 frames of each S05 camera. The SigLIP2-B embedding is generic, so a Re-ID-trained model may change the absolute numbers. The difference in coverage does not depend on the embedding.
- **Padded GT boxes:** IoU values against the GT are bounded at about 0.5 even for tight boxes.
- **Attribute prompts** were judged visually on crops, and their recall is unknown.
- **Internal workaround:** the point-prompt workaround uses an internal field of the sam3 session state and may break with other sam3 versions. The internal error on c022 and c034 was not investigated further.
- **Hardware:** all speeds were measured on one laptop GPU under WSL2.

---

## 11. Contents of this directory
| Path | Contents |
|---|---|
| `pyproject.toml`, `uv.lock`, `.python-version` | uv environment |
| `common.py` | Dataset access, resource guards, box utilities, tracking evaluation, GT labelling of tracklets |
| `sam_utils.py` | SAM3 / SAM3.1 construction (with the `start_session` workaround), JPEG frame folders, text-prompt tracking |
| `tracklets.py` | YOLO26x + ByteTrack, tracklet filter, crops, SigLIP2-B embedding |
| `sam_clip.py`, `yolo_clip.py` | Test 1: one clip with SAM3 / SAM3.1 and with YOLO26x + ByteTrack |
| `sam_chunks.py` | Test 2: chunked SAM3.1 with IoU linking |
| `gallery_search.py` | Test 3: SAM3.1 and YOLO galleries and photo search |
| `sighting_mask.py` | Test 4: point-prompted mask of a confirmed sighting |
| `sam_prompt_video.py` | Test 5: attribute prompts |
| `plot_results.py` | Figures 1–5, 7 and 9 |
| `results/` | Result JSON of every run, the per-frame object counts behind Figure 2 (`objects_per_frame_S02_c009.json`) and the figures (`results/figures/`) |
| `cache/`, `logs/`, `weights/` (not committed) | Frame folders, tracks, annotated videos, run logs, YOLO weights |
