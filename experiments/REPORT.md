# CityFlowV2 Vehicle Re-ID Project: Experiment Report on the Implementation Direction

Experiment location: `experiments/` (scripts, result JSON, logs, figures); SAM experiments in `poc-sam/`; web demo in `poc-v2/` · Target proposal: `proposal.md`

---

## 0. Summary

| Question | Conclusion |
|---|---|
| SAM3 vs SAM3.1 | On short segments both models deliver very high quality (recall/IDF1 ≥ 0.99 over 90 frames). However, they are **hard to use as the main tracker** for 1080p traffic video on this laptop GPU.<br>• **SAM3**: about 0.6 fps. VRAM grows steadily as frames accumulate and reaches the 20 GiB VRAM cap at about frame 115.<br>• **SAM3.1**: about 2–3 fps. The default `max_num_objects=16` quickly fills up with parked vehicles, so newly entering vehicles are missed (recall 0.63 over 300 frames). Raising the cap to 32 gives only 0.76, and 64 runs out of VRAM (OOM). |
| Can the whole video be tracked in 300-frame pieces? | **Yes.** Splitting the video into chunks that overlap by 30 frames and stitching IDs by IoU over the overlap raises IDF1 from 0.615 to **0.800**.<br>On the same segment, however, **YOLO26x + ByteTrack** applied to the whole video in one pass reaches IDF1 **0.965**, runs more than 15× faster (about 44–48 fps vs 2–3 fps) and uses only about 1.5 GB of VRAM. A YOLO-family detector + tracker combination is therefore recommended for single-camera tracking. |
| Can the same vehicle be found in CCTV from other areas (Re-ID)? | **Yes, but a vehicle-specific Re-ID model is essential.** Single-photo search over the detected tracks of the entire held-out S05 (19 cameras) gives the following (Rank-1 / Recall@5 / mAP).<br>• SigLIP2-ReID: **0.551 / 0.789 / 0.381**<br>• CLIP-ReID (VeRi): 0.390 / 0.599 / 0.209<br>• Generic CLIP: 0.119 / 0.253 / 0.053<br>DINOv2 is lower still. |
| Can the route be tracked as well? | **Partially.** Full S05 (334 vehicles, 4.9 cameras per vehicle on average).<br>• Automatic clustering (SigLIP2 + time prior): route recall and precision both about 0.54; only 5% of routes are recovered almost completely.<br>• Once the user confirms one sighting, the time prior can re-rank the remaining candidates (CLIP-ReID Recall@5 0.70 → 0.86).<br>A semi-automatic demo of the form **"search → user confirmation → time-prior re-ranking → timeline"** is therefore realistic. |
| Does time synchronization help? | **Yes, but it must be learned per camera pair.**<br>• A single time window for the whole scenario has almost no effect. Inter-camera travel times differ by more than 10× between S02 and S05.<br>• Camera-pair travel-time ranges learned on S04 (training, same cameras as S05) raise the CLIP-ReID track-to-track matching mAP from 0.342 to **0.427**.<br>• With the strongest model (SigLIP2), however, cutting candidates actually lowers performance (0.708 → 0.618). We therefore decided to apply the time prior only after the user confirms a sighting (§9.3.6). |

**Changes resulting from the architecture review (§9)**

Comparing per-stage alternatives in PoCs led to the three changes below. The remaining choices (YOLO26x, box-size weighted mean, numpy index, time prior applied after user confirmation) were kept after their rationale was confirmed.
- **Tracker:** ByteTrack → **BoT-SORT**. S05 IDF1 0.929 → 0.946 at no extra cost; fewer track breaks.
- **Re-ID:** pretrained CLIP-ReID → **SigLIP2-B fine-tuned on the CityFlow training scenarios**
  - S05 image search mAP 0.322 → **0.685**
  - Detection pipeline R1 0.390 → **0.627**
  - Cross-camera association IDF1 0.19 → **0.35**
- **Overall architecture:** **vehicle (cluster) view added** to the tracklet list. Camera recall@10 0.822 → 0.871.

**Additional DINOv3 evaluation:** after access was granted, the model was evaluated in the same way. Pretrained as is, it reaches S05 mAP 0.209 (ViT-B); after fine-tuning it reaches 0.487, still below fine-tuned SigLIP2-B (0.685), so the Re-ID decision stands (§9.3.3).

Scripts for each candidate architecture (`experiments/arch_a~c_*.py`, `poc-sam/arch_d_sam3_search.py`) are listed in §9.6.

**Environment issues requiring immediate action**

1. In the `nyu-cv` environment (Python 3.14 + NumPy 1.26.4), **NumPy silently returns wrong results** (§1.3, `numpy-bug.md`). This is a known NumPy bug (#28681). The project environment must be rebuilt on **Python 3.12**, or, if SAM is not used, NumPy must be upgraded to **2.3.3 or later**. The NumPy in the same environment is also built without BLAS, which makes matrix multiplication about 200× slower.
2. **Speed varies widely with the GPU state.**
   - Early in the experiments the GPU was held by a **software power cap (SW power cap)**: clock 225 MHz, power about 30 W, FP16 matrix multiplication at 9.4 TFLOPS.
   - After a Windows setting change, **all speed figures in this report were re-measured.** No other process used the GPU during measurement, and clock, power and temperature were logged for each step (§2.1, `logs/gpu_watch.log`).
   - Under full GPU load, however, this laptop **reaches 87°C within 30 s and enters thermal throttling (SW thermal slowdown)**. The clock then drops to about 1.1 GHz and matrix multiplication throughput falls from 64 to 44 TFLOPS.
   - During actual experiment workloads: clock 1.4–2.2 GHz, temperature 76–87°C. Long-running jobs should be run only once adequate cooling is ensured.

---

## 1. Experimental Setup and Caveats

### 1.1 Data Split (Recommended)
| Purpose | Scenarios | Notes |
|---|---|---|
| Training (fine-tuning, time-prior learning) | S01, S03, S04 | 184 vehicles, 7,665 crops |
| Validation (threshold and hyperparameter selection) | **S02** | 4 cameras / 145 vehicles. A single intersection, so inter-camera travel times are short (median gap between ground-truth pairs 1.2 s, 99% within 15 s). |
| Held-out test | **S05** | 19 cameras / 337 vehicles. Spans several intersections, so travel times are long (median gap 24 s, 99% within 194 s). |
| Demo only | S06 | No GT, so no quantitative evaluation. |

- S04 and S05 share cameras (c016–c036) but differ in time period and vehicles. The official AIC split has the same structure, so learning the time prior on S04 and applying it to S05 is valid. The final report must, however, state that fine-tuning the Re-ID model on S04 gives an advantage on the same cameras.
- For S05, both GT-tracklet Re-ID (§5) and the full pipeline (§6) are evaluated on **all frames** (19 cameras, about 74k frames).

### 1.2 Pitfalls of the CityFlowV2 GT (must be handled in the evaluation code)
1. **Only vehicles that pass through 2 or more cameras are labeled.** Evaluated as is, parked vehicles and vehicles seen in only one camera all count as false positives (FP). Single-camera tracking evaluation therefore excludes predictions that do not overlap the GT (GT-masked).
2. **GT boxes are drawn larger than the vehicle body.** Compared with the tight boxes of YOLO or SAM, the median area ratio is 0.48, i.e. the GT boxes are about 2× larger. Comparison figure: `results/figures/gt_box_padding_S02_c009_f150.jpg` (green = GT, red = YOLO, blue = SAM3.1).
   - At IoU 0.5, recall stays at about 0.42 even when vehicles are detected correctly.
   - At IoU 0.3, 94% of the GT boxes are matched. → **All tracking evaluation uses IoU 0.3.** Alternatively, the box enlargement ratio can be calibrated on the training scenarios and evaluation done at IoU 0.5.
3. **The GT labels only part of the interval in which a vehicle is visible (inside the ROI).** For example, the GT covers frames 57–116, while the predicted track follows the same vehicle from frame 1 to 121.
   - The initial criterion was "same vehicle if at least 50% of the predicted frames overlap the GT", which gave a GT link rate of only 42%.
   - Changing it to "same vehicle if at least 50% overlaps **within the frame interval where the GT exists**" raised the rate to 86.7% on S02 and 93.1% on S05.
4. There was no frame-number misalignment between video and GT (offset 0 fits best).

### 1.3 Python 3.14 + NumPy 1.26.4 Bug (Important)
NumPy 1.26 officially supports only up to Python 3.12, but the current `nyu-cv` environment runs Python 3.14. The root-cause analysis, per-version reproduction and audit of the impact on the experiments are documented separately in **`numpy-bug.md`**.

With this combination, **arrays of 256 KiB or more created inside a function are overwritten in place during operator evaluation such as `y & b`.** The reproduction below confirms this.

The cause is NumPy's **temporary elision** optimization. Python 3.14's `LOAD_FAST_BORROW` optimization makes the reference count of local-variable arrays appear as 1, and NumPy 1.26 mistakes them for disposable temporaries. This is a known issue (NumPy #28681), fixed in NumPy 2.3.0.

```text
$ ~/miniforge3/envs/nyu-cv/bin/python -I experiments/elision_repro.py
python 3.14.7 numpy 1.26.4 n=  3000000: y.sum() = 10      (expected 300000)
$ experiments/.env312/bin/python -I experiments/elision_repro.py     # Python 3.12 + NumPy 1.26.4
python 3.12.16 numpy 1.26.4 n=  3000000: y.sum() = 300000 (expected 300000)
```

- All metrics in §2–§6 were recomputed in the Python 3.12 environment (`.env312`) for cross-validation; the only computation actually affected was one S05 threshold metric.
- Some §9 experiments computed their metrics in the same combination (`.venv`) and were additionally re-verified. All metrics used in this report were identical; only some IDP values not used in the report were wrong (by up to 0.016) and have been corrected (`numpy-bug.md` §7).
- The NumPy 1.26.4 in the same environment was built from source without BLAS, which makes matrix multiplication about 200× slower than a normal build. The numpy search times in §9.3.7 were re-measured for this reason.
- **Recommended:** Python 3.12 + NumPy 1.26.4 if SAM is included; without SAM, Python 3.14 + NumPy 2.3.3 or later is also possible (`numpy-bug.md` §6). The current combination (3.14 + 1.26.4) must not be used. NumPy 2.x releases below 2.3.0 have the same bug on 3.14.

### 1.4 Preventing WSL OOM (`run_safe.sh`)
- **RAM:** every heavy job is wrapped in `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=2G`, which applies a cgroup memory cap.
  - Exceeding the cap kills only that job; the `init.scope` OOM that brings down all of WSL does not occur (verified directly).
  - The WSL crashes early in the experiments were caused precisely by this `init.scope`-level OOM.
- **VRAM:** a VRAM cap is applied with `torch.cuda.set_per_process_memory_fraction(0.6~0.85)` (`common.gpu_guard`).
  - On WSL, VRAM overflow spills into Windows shared memory instead of raising an error. This memory is not counted by the cgroup cap and is drastically slower.
  - With the cap in place, PyTorch raises an OOM error immediately. The SAM3.1 64-object and SAM3 120-frame experiments failed safely in this way.
- **Monitoring:** GPU usage and available RAM are logged to `logs/*.mon` every 10 s.
- **Video handling:** frames are streamed one at a time instead of loading the whole video into memory. The direct cause of the early WSL crashes was the sam3 cv2 loader converting the entire video to float32.
- Throughout the experiments, available WSL RAM never fell below 10.8 GiB, and peak GPU memory use was 21.1 GB, within the physical VRAM (23.9 GB).

### 1.5 Open-Source Models Used
| Category | Model | Notes |
|---|---|---|
| Segmentation and tracking | SAM3 (`facebook/sam3`), SAM3.1 (`facebook/sam3.1`) | Text prompt `"car"` |
| Detection | YOLO26x / 26l / 26m, YOLO11x (Ultralytics, COCO-pretrained) | Vehicle classes: car, bus, truck |
| Tracking | ByteTrack (built into Ultralytics) | |
| Generic features | DINOv2-S/B (CLS, GeM), CLIP ViT-B/16 | |
| Vehicle Re-ID | CLIP-ReID ViT-B/16 (trained on VeRi-776) | `occurra/vehicle_vit_clip_reid` weights loaded through our own PyTorch implementation. Input normalization 0.5; feature = concatenation of the 768-d CLS and the 512-d projection (selected on S02) |
| Vehicle Re-ID | SigLIP2-NaFlex ReID 512d (`occurra/vehicle_reid_siglip2_naflex_512d`) | ⚠️ **Training data undisclosed.** If CityFlow or AIC Re-ID data were used for training, the S05 evaluation may be contaminated. Treated only as a **reference upper bound** until verified. |

The models additionally compared in §9 (detectors, trackers, Re-ID backbones) are listed in the tables of §9.3.

---

## 2. Experiment 1: SAM3 vs SAM3.1 vs YOLO + ByteTrack (Single Clip)

Setup: S02 c009 frames 1–300 (47 GT vehicles, 1920×1080). Metrics use IoU 0.3, GT-masked. SAM boxes are computed from the largest connected component of the mask (see Observations below).

| Method | Frames 1–90 (17 vehicles) recall / IDF1 | Frames 1–300 (47 vehicles) recall / IDF1 | Speed* | Peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| SAM3 (3.0) | 0.993 / 0.996 | **Failed**: exceeded the 20 GiB VRAM cap at about frame 115 | 0.59 fps (90 frames) | 18.1 GiB (90 frames) | 8.0 GiB |
| SAM3.1 default (16 objects, batch 4) | 0.640 / 0.776 | 0.631 / 0.534 | 2.92 fps | 15.3 GiB | 7.7 GiB |
| SAM3.1 (32 objects, batch 2) | 0.996 / 0.994 | 0.764 / 0.724 | 2.04 fps | 19.5 GiB | 9.1 GiB |
| SAM3.1 (64 objects) | Out of VRAM (cap 20.3 GiB) | | | | |
| **YOLO26x (640) + ByteTrack** | 0.958 / 0.975 | **0.944 / 0.947** | **47.5 fps** (44.2 when processing S05's 62k frames continuously) | about 1.5 GB | about 2.5 GB |
| YOLO26x (1280) + ByteTrack | 0.962 / 0.951 | 0.944 / 0.917 | 33.7 fps | | |
| YOLO11x (1280) + ByteTrack | 0.962 / 0.968 | 0.942 / 0.926 | 34.1 fps | | |
| YOLO26l (640) + ByteTrack | 0.982 / 0.970 | 0.949 / 0.916 | 49.5 fps | | |
| YOLO26m (640) + ByteTrack | 0.980 / 0.982 | 0.949 / 0.932 | 58.6 fps | | |

\* All speeds were re-measured after the GPU power cap was lifted, with exclusive use of the GPU. The GPU state during measurement is given in §2.1.
- YOLO: 1000 frames processed, first 30 frames (model initialization) excluded. Includes video decoding and tracking.
- SAM: throughput of the propagation stage after prompting. Model loading (13–26 s) and the first prompt (14–17 s) excluded.

### 2.1 Measurement Conditions (`results/bench2_summary.json`, `logs/gpu_watch.log`)
| Measurement | Median GPU clock (p10–p90) | Peak temperature | Share of time thermally throttled | Result |
|---|---|---|---|---|
| FP16 matrix multiplication (full GPU load check) | 1128 MHz (1080–1635) | 87°C | 83% | 48.5 TFLOPS (64 at start → 44 after 30 s) |
| 5 YOLO variants (1000 frames each) | 1425–2164 MHz | 76–79°C | 0% | See table |
| YOLO26x (640), 16 S05 cameras continuously (24 min) | 1785 MHz (1635–1894) | 82°C | 0% | 44.2 fps |
| SAM3.1 16 objects / 32 objects | 1635 / 1537 MHz | 85 / 84°C | 0% | 2.92 / 2.04 fps |
| SAM3 90 frames | 1560 MHz (1275–1755) | 87°C | 16% | 0.59 fps |
| 4 Re-ID embedding models | 1065 MHz (675–1275) | 79°C | 0% | 166–391 images/s (§7.1) |

- No other process used the GPU during measurement.
- Thermal throttling occurred mainly in GPU-saturating work such as matrix multiplication; the actual experiment workloads mostly ran at 1.4–2.2 GHz without throttling.
- The "power cap" flag in the GPU log was also on most of the time, but this flag appears normally whenever the GPU raises its clock up to the power cap (about 112 W).
- **Comparison with earlier measurements (power-capped, 225–577 MHz)**
  - SAM3: 0.10 → 0.59 fps
  - YOLO26x (1280): 7.2 → 33.7 fps
  - YOLO11x: 8.4 → 34.1 fps
  - SAM3.1 (32 objects): 2.3 → 2.0 fps, essentially unchanged. SAM3.1 appears to be bottlenecked by the CPU and memory rather than by GPU compute.
- In YOLO + ByteTrack, video decoding and tracking run on the CPU, so GPU utilization stays at 20–40%. Switching to smaller models (26l, 26m) therefore does not increase speed much. The accuracy difference is also small, so YOLO26m is a sufficient option if the schedule is tight.

**Observations**
- **The SAM3.1 object cap is the bottleneck.**
  - 13 objects, including parked vehicles, were detected in the first frame; after reaching 17 at frame 9, no new vehicle was added.
  - Increasing `max_num_objects` also increases VRAM: 15.3 GiB for 16 (batch 4), 19.5 GiB for 32 (batch 2).
- **SAM3 (3.0) has no object cap, but** it keeps a separate tracking state per object, so VRAM keeps growing by about 45 MB per frame.
- **SAM's default boxes must not be used.** Scattered pixels outside the mask sometimes enlarge the box by hundreds of px.
  - Default boxes give recall 0.115 at IoU 0.5; recomputing the boxes from the largest connected component of the mask raises it to 0.399.
  - Boxes must therefore be computed from the largest component, as in `common.mask_to_box_largest_cc`.
- **Estimated cost for the full dataset:** 215 min × 10 fps ≈ 129k frames
  - YOLO26x + ByteTrack: about 50 min (at 44 fps)
  - SAM3.1: 12–18 h, plus the model start-up time (30–40 s) of every chunk; recall is also limited by the object cap.
  - SAM3: about 61 h. VRAM also runs out beyond about 115 frames, so it can only run in chunks of 90 frames or fewer.

## 3. Experiment 3: SAM3.1 Chunking + Stitching

Setup
- Video: S02 c009 frames 1–1,110, 73 GT vehicles (8 of which cross a chunk boundary)
- Chunks: 300 frames with a 30-frame overlap, 4 in total. Each chunk runs in a separate process. SAM3.1 with 32 objects and batch 2; per-chunk throughput about 2.1 fps.
- Stitching: for every pair of tracks from two chunks, the mean IoU over the overlap is computed, and pairs with IoU ≥ 0.5 under Hungarian matching are linked to the same ID (`exp3_stitch.py`).

| Method | IDF1 | IDP | IDR | recall | ID switches | Predicted IDs per GT track |
|---|---|---|---|---|---|---|
| New IDs in every chunk | 0.615 | 0.669 | 0.570 | 0.851 | 15 | 1.25 |
| **Stitched by IoU** | **0.800** | 0.870 | 0.741 | 0.851 | 6 | 1.10 |
| YOLO26x + ByteTrack (whole video) | 0.965 | 0.972 | 0.958 | 0.967 | 12 | 1.08 |

**Conclusion**
- Chunking keeps GPU memory constant, and the ID breaks at chunk boundaries are mostly resolved by IoU stitching.
- The remaining loss is the recall drop caused by the SAM3.1 object cap.
- **SAM is therefore suited to a demo feature that "shows pixel-level masks over a short segment (300 frames or fewer) around a confirmed sighting".**

## 4. Experiment 2: YOLO26x (640) + ByteTrack Single-Camera Tracking (All Cameras)

| Scenario | Cameras | GT tracks | recall | IDF1 | IDP | IDR | Predicted IDs per GT track | Dominant-ID coverage |
|---|---|---|---|---|---|---|---|---|
| S02 | 4 | 450 | 0.966 | 0.920 | 0.901 | 0.941 | 1.13 | 0.90 |
| S05 (all frames) | 19 | 1,779 | 0.985 | 0.929 | 0.909 | 0.951 | 1.22 | 0.95 |

"Dominant-ID coverage" is the percentage of a GT track's frames covered by the predicted ID most often matched to that track.

**Gallery filtering** (`exp5a`): removes short tracks (fewer than 10 frames), tracks outside the ROI and stationary tracks (parked vehicles).
- S05: 8,787 raw tracklets → 2,640
  - 4,221 short, 1,864 stationary and 62 outside-ROI tracks removed
  - GT-tracklet link rate 91.7% (1,632 of 1,779)
- S02: 1,226 → 567, link rate 86.7%

## 5. Experiment 4: Re-ID on GT Tracklets (Re-ID Performance Excluding Detection Errors)

**Evaluation protocol**
- Query: the single crop with the largest box per GT tracklet (simulating a user-uploaded photo)
- Gallery: tracklets from **other cameras**
- Metrics: Rank-1, Recall@5 and mAP, as in the proposal
- Up to 10 crops per tracklet, sampled uniformly

### 5.1 Model Comparison (single image → tracklet mean, R1 / R5 / mAP)
| Model | S02 (validation) | S05 (held-out) |
|---|---|---|
| DINOv2-S (CLS) | 0.056 / 0.169 / 0.068 | 0.155 / 0.284 / 0.042 |
| DINOv2-B (CLS) | 0.078 / 0.207 / 0.087 | 0.122 / 0.258 / 0.043 |
| DINOv2-B (GeM) | 0.082 / 0.176 / 0.077 | 0.189 / 0.354 / 0.057 |
| CLIP ViT-B/16 | 0.218 / 0.391 / 0.224 | 0.255 / 0.421 / 0.103 |
| **CLIP-ReID (VeRi)** | **0.676 / 0.922 / 0.688** | **0.543 / 0.698 / 0.298** |
| SigLIP2-ReID ⚠️ | 0.902 / 0.991 / 0.881 | 0.733 / 0.883 / 0.618 |

- **Generic features (DINOv2, CLIP) alone make cross-camera vehicle Re-ID practically impossible.** The viewpoint changes drastically (front, rear, side), and many vehicles share the same model and color. Among the 2025 generic models compared later, however, SigLIP2-B outperforms the vehicle-specific CLIP-ReID even without training (§9.3.3).
- **A vehicle-specific Re-ID model or adaptation to vehicle data is essential.** This gives a clear answer to the proposal's "pretrained vs vehicle-specific" comparison question.
- The same vehicle passing 18 S05 cameras: `results/figures/same_vehicle_18_cameras_S05.jpg`. Viewpoint change is the core difficulty.
- Retrieval example figure: `results/figures/retrieval_clipreid_pt_c05_S05.jpg` (correct matches outlined in green, wrong ones in red). Failures occur on similar vehicle models of the same color.

### 5.2 Single Frame vs Multi-Frame Aggregation (proposal comparison item, CLIP-ReID, S05 R1 / R5 / mAP)
| Gallery track representation | Result |
|---|---|
| Single middle crop | 0.465 / 0.646 / 0.242 |
| Mean of K crops | 0.543 / 0.698 / 0.298 |
| Box-size weighted mean of K crops | 0.568 / 0.720 / 0.322 |
| Maximum similarity over the K crops | 0.574 / 0.723 / 0.327 |
| Mean-pooling mAP vs number of crops | K=1: 0.170 → K=3: 0.294 → K=5: 0.297 → K=10: 0.298 |

- **3–5 crops are enough.** Beyond that, performance barely improves, so gallery storage and computation time can be saved.
- In track-to-track matching, a simple mean of the query track can be worse than its single largest crop (S02 mAP 0.615 vs 0.688), because distant, blurry crops get mixed in. A weighted mean is needed (0.683 with box-size weighting).

### 5.3 Effect of Time Synchronization (track-to-track matching, S05 R1 / R5 / mAP)
Candidates that fail the time prior were not removed but only pushed down the ranking, so all settings are compared on the same query set. All time priors were learned from the S04 (training) GT.

| Track representation | Time prior | CLIP | CLIP-ReID | SigLIP2 ⚠️ |
|---|---|---|---|---|
| Simple mean | None | 0.278 / 0.450 / 0.093 | 0.592 / 0.732 / 0.300 | 0.772 / 0.913 / 0.630 |
| Simple mean | Single global time window (149 s) | 0.300 / 0.476 / 0.109 | 0.618 / 0.767 / 0.331 | 0.801 / 0.927 / 0.659 |
| Simple mean | **Camera-pair travel-time range** (572 pairs) | 0.371 / 0.584 / 0.195 | 0.631 / 0.811 / 0.391 | 0.831 / 0.909 / 0.594 |
| Box-size weighted mean | None | 0.309 / 0.493 / 0.120 | 0.621 / 0.758 / 0.342 | 0.803 / 0.928 / **0.708** |
| Box-size weighted mean | **Camera-pair travel-time range** | 0.405 / 0.605 / **0.224** | 0.646 / 0.817 / **0.427** | **0.850** / 0.915 / 0.618 |

- The single global time window has almost no effect, because the scale of travel times differs between scenarios (at the 99% level: S02 15 s, S05 194 s).
- A **camera-pair travel-time model (camera-link model)** raises the mAP of weak and medium models by 1.3–2.1× (CLIP 0.093 → 0.195, CLIP-ReID 0.300 → 0.391).
- With the strongest model (SigLIP2), however, Rank-1 rises but mAP falls. With only 71 vehicles in S04, the travel-time ranges are learned too narrowly and cut off correct matches that fall outside them.
  - A score-weighting alternative (KDE) was tested in §9.3.6 but had no effect with the current training data. The time prior is therefore applied only after user confirmation.
- **Image queries carry no capture time.** Two approaches were therefore tested.
  - Using the time of the top-1 result as the reference makes results worse when the top-1 is wrong (CLIP-ReID Recall@5 0.698 → 0.618).
  - Once **the user confirms one correct sighting**, the remaining candidates can be re-ranked relative to its time: CLIP-ReID 0.683 / **0.855** / 0.396, SigLIP2 0.864 / 0.962 / 0.607. R1 includes the effect of the user confirmation itself and should be read as an upper bound. → Rationale for the "confirm → re-rank" interaction in the demo.

### 5.4 "Not found" Threshold (Proposal Requirement)
The cosine-similarity threshold that maximizes F1 on S02 was applied unchanged to the query–candidate pairs of S05.

| Model | Threshold | S05 precision / recall / F1 |
|---|---|---|
| CLIP-ReID | 0.949 | 0.167 / 0.207 / 0.185 (F1 0.445 on S02 itself) |
| SigLIP2 ⚠️ | 0.767 | 0.600 / 0.450 / 0.514 |
| CLIP | 0.910 | 0.017 / 0.153 / 0.030 |

- **Absolute similarity thresholds do not generalize well across scenarios.** CLIP-ReID is particularly unstable: correct-pair similarities lie in 0.88–0.95 and the top 1% of wrong pairs at 0.94, all packed into a narrow range.
- Mean-centering (subtracting the gallery mean) keeps the ranking but widens the score range, so it is useful as preprocessing before a threshold is set.
- Recommended approach: rather than "show if similarity ≥ X", **always show the top K together with a confidence indicator**. The "Not found" decision is better learned on S02 from a combination of the top-1 score, the gap between the top-1 and top-2 scores, and per-camera normalized scores.

### 5.5 Lightweight Domain Adaptation (`exp4d`)
Only a single linear projection (256-d) was trained on top of frozen features. The training data are the 184 vehicles of S01, S03 and S04, and the number of training epochs was selected on S02.

| Model | Metric | Before adaptation | After adaptation |
|---|---|---|---|
| CLIP | Image search mAP (S02) | 0.224 | 0.600 |
| CLIP | Image search mAP (S05) | 0.103 | **0.225** |
| CLIP | Track matching + camera-pair time prior mAP (S05) | 0.224 | 0.423 |
| CLIP-ReID | Image search mAP (S02) | 0.688 | 0.747 |
| CLIP-ReID | Image search mAP (S05) | 0.298 | **0.287** (drop) |
| CLIP-ReID | Track matching + camera-pair time prior mAP (S05) | 0.427 | 0.459 |

- **For generic models the effect is large even with little data.**
- **For a model already specialized for vehicles, a linear projection alone does not generalize to S05.** With only 184 training vehicles, it appears to overfit to S02.
- Improving Re-ID therefore requires **fine-tuning down to the backbone**: an ID classification loss combined with a triplet loss, camera-aware sampling of training examples, and data augmentation. The CityFlow training scenarios and VeRi-776 can serve as training data. → Verified with a PoC in §9.3.3.

## 6. Experiment 5: Full Pipeline (Detected-Tracklet Gallery, All S05 Frames)

**Pipeline**
1. Per-camera tracks from YOLO26x (640) + ByteTrack
2. Filtering (§4)
3. 5 crops extracted per tracklet
4. Embeddings computed and averaged per tracklet to form the gallery
5. Search with GT photo queries

### 6.1 Image Search: GT-Tracklet Gallery vs Detected-Tracklet Gallery (Error Decomposition)
| Model | GT gallery R1 / R5 / mAP (§5.1) | **Detection gallery** R1 / R5 / mAP | mAP loss |
|---|---|---|---|
| CLIP | 0.255 / 0.421 / 0.103 | 0.119 / 0.253 / 0.053 | −49% |
| CLIP-ReID | 0.543 / 0.698 / 0.298 | **0.390 / 0.599 / 0.209** | −30% |
| SigLIP2 ⚠️ | 0.733 / 0.883 / 0.618 | **0.551 / 0.789 / 0.381** | −38% |

The GT gallery uses 10 crops per tracklet and the detection gallery 5. Performance is nearly identical at 5 crops or more (§5.2).

- For 1,776 of the 1,779 queries, the correct vehicle actually exists in the gallery. Vehicles missed entirely at the detection stage account for only 0.2%.
- Main sources of the loss
  - **Track breaks:** one GT track is split into 1.22 predicted tracks, which spreads the correct match over several entries.
  - **Vehicles absent from the GT:** 865 of the remaining 2,640 tracklets are vehicles not in the GT, which adds confusable candidates.
  - **Crop quality:** crops that show only part of the vehicle or an occluded vehicle are mixed in.
- On S02 (validation), CLIP-ReID scores 0.676 / 0.922 / 0.688 on the GT gallery and 0.538 / 0.774 / 0.540 on the detection gallery.
- Deciding sightings with the S02 threshold gives, on S05, CLIP-ReID precision 0.12 / recall 0.13 and SigLIP2 precision 0.51 / recall 0.15. As in §5.4, threshold calibration is needed.

### 6.2 Cross-Camera Association: Grouping All Tracklets into Vehicles (`exp5c`)
- Method: grouping by average similarity; temporally overlapping tracklets from the same camera are never placed in the same group. Only groups spanning 2 or more cameras are output.
- Evaluation: IDF1 over all cameras combined, as in AIC (IoU 0.3).
- Threshold τ selected on S02.

| Model | Time prior | S02 IDF1 | S05 IDF1 (IDP / IDR) |
|---|---|---|---|
| CLIP-ReID | Camera-pair travel time | 0.421 | 0.191 (0.141 / 0.296) |
| CLIP-ReID | Single global time window | 0.421 | 0.152 |
| CLIP-ReID | Appearance only | 0.351 | 0.151 |
| SigLIP2 ⚠️ | Camera-pair travel time | 0.403 | **0.308** (0.235 / 0.447) |
| SigLIP2 ⚠️ | Single global time window | 0.403 | 0.292 |
| SigLIP2 ⚠️ | Appearance only | 0.361 | 0.290 |

The camera-pair travel-time prior was best for both models (CLIP-ReID +0.04, SigLIP2 +0.02).

### 6.3 Route-Level Evaluation (`exp5d`, 334 S05 vehicles seen in 2 or more cameras, 4.9 cameras per vehicle on average)
| Model + time prior | Route recall | Route precision | Route almost fully recovered (recall and precision both ≥ 0.8) |
|---|---|---|---|
| SigLIP2 + camera-pair time prior | 0.54 | **0.54** | 5.4% |
| SigLIP2, appearance only | 0.57 | 0.45 | 4.5% |
| CLIP-ReID + camera-pair time prior | 0.59 | 0.30 | 1.8% |
| CLIP-ReID, appearance only | 0.53 | 0.23 | 0.3% |

- The time prior mainly raises **route precision** (SigLIP2 0.45 → 0.54, CLIP-ReID 0.23 → 0.30), because it keeps similar vehicles from other cameras out of the route.
- The results are lower than the earlier evaluation on only the first 200 s of S05, made before the re-measurement (SigLIP2 route recall and precision about 0.58). On the full video there are more vehicles and more look-alikes.

**Interpretation**
- Fully automatic route recovery is not yet adequate with methods this simple. The top AIC22 teams reached IDF1 0.8 or higher on S06 with the following components:
  - Vehicle entry/exit zone modeling
  - Camera-pair travel-time models
  - Large Re-ID ensembles
- The proposal's goal, however, is **"to search with a single photo and show sighting candidates and a timeline"**, and for this goal image search plus re-ranking after user confirmation (§5.3) already yields a meaningful demo.

---

## 7. Recommendations for Concretizing the Project

### 7.1 System Architecture (Offline Indexing + Online Search)
This is the v2 architecture, which reflects the comparison of alternatives in §9. The rationale for each decision is recorded in the decision log in §9.5.

```mermaid
flowchart LR
  subgraph OFF["Offline indexing (once per camera)"]
    V["CCTV video"] --> D["Detection YOLO26x 640<br/>(D-FINE-X + NMS if accuracy or license comes first)"]
    D --> T["Tracking BoT-SORT<br/>(no GMC, no Re-ID)"] --> F["Track filter<br/>length, ROI, stationary vehicles"] --> C["3–5 crops"]
    C --> R["Re-ID: SigLIP2-B<br/>fine-tuned on CityFlow training scenarios"] --> A["Tracklet embedding<br/>box-size weighted mean"]
    A --> I1[("Tracklet index<br/>numpy · FAISS HNSW at 1M+")]
    A --> CL["Cross-camera clustering<br/>average linkage τ=0.75 + camera-pair time"] --> I2[("Vehicle index<br/>multi-view mean embedding")]
    TR["Training GT S01, S03, S04"] --> R
    TR --> P[("Camera-pair travel time")]
    P --> CL
  end
  subgraph ON["Online search (Gradio)"]
    Q["User photo"] --> QE["Re-ID embedding"]
    QE --> S1["Sighting list<br/>top-K tracklets"]
    QE --> S2["Vehicle candidates<br/>top-K clusters = routes"]
    S1 --> U{"User confirmation"}
    S2 --> U
    U -->|"Sighting confirmed"| RR["Re-rank by camera-pair travel time"] --> TL["Timeline and map<br/>('Not found' if confidence is low)"]
  end
  I1 --> S1
  I2 --> S2
  P --> RR
```

- The index is small. Even all of S05 amounts to a few thousand tracklets × 512–1280 dimensions, so a search is a single matrix multiplication (0.1 ms per query). At 1M entries it still takes only 12 ms; switch to FAISS HNSW beyond that or when there are many concurrent queries (§9.3.7).
- Offline processing cost for all 129k frames on the laptop: about 50 min for YOLO26x + tracking (frame-by-frame processing, 44 fps). Running batched detection and tracking separately cuts this to about 26 min for detection (§9.3.1).
- Embedding runs at 166–391 images/s (SigLIP2 166, DINOv2-B 182, CLIP-ReID 329, CLIP 391), so the 13k S05 detection crops take 1–2 min. On NYU HPC, cameras can be processed in parallel.

### 7.2 Re-ID Model Plan
1. **Base model: SigLIP2-B fine-tuned down to the backbone on the CityFlow training scenarios (S01, S03, S04; 184 vehicles)** (`alt3_reid_finetune.py`, `weights/ft_siglip2b_s134.pt`). Effect confirmed with a PoC (§9.3.3).
   - S05 image search mAP: 0.410 → 0.685
   - Detection pipeline R1: 0.627
   - Outperforms SigLIP2-ReID, whose training data is undisclosed, despite being trained only on public data.
   - CLIP-ReID (VeRi) is kept as a baseline. Fine-tuned in the same way, it reaches only 0.413.
   - DINOv3-B was also fine-tuned in the same way but reached only S05 mAP 0.487 and was not adopted (§9.3.3).
2. **Key work for November:** advanced fine-tuning
   - More training crops: currently 10 per track → 30 or more
   - Add external data such as VeRi-776
   - Augmentation and learning-rate tuning
   - Number of trained blocks: currently only the last 4 blocks are trained
   - Training only a linear projection has already been shown not to generalize (§5.5).
   - Training samples must always include correct pairs from different cameras.
   - If AIC Track 2 (CityFlow-ReID) data is used, first check whether it overlaps with the S05 cameras or time periods.
3. **SigLIP2-ReID:** high performance, but its training data is not public. Until verified, it is used only as a demo alternative or upper-bound reference; official reported figures must come from models with clear provenance.
4. **Multi-frame aggregation:** box-size weighted mean of 3–5 crops. Quality weighting gave no gain (§9.3.4).
5. **For further study:** aggregation that accounts for vehicle orientation (front, rear, side). Re-ranking (k-reciprocal etc.) gives little gain with the recommended model and is kept only as an option. Background-removed crops lowered performance and are excluded (§9.3.4, §9.3.5).

### 7.3 Use of Time Synchronization
- **Camera-pair travel-time ranges** are learned from the training GT (S04 for S05).
  - Camera pairs never seen in the training GT fall back to the global time window.
- Image queries carry no capture time, so the time prior is applied **after the user confirms a sighting**: candidates outside the range relative to the confirmed sighting time are pushed down (§9.3.6).
- The time prior is not applied to the automatic results before confirmation. With a strong Re-ID model, always applying it actually lowers mAP.
- The score-weighting approach (KDE) had no effect with the current training data (71 vehicles in S04). It will be retested once more training data is available.
- Automatic route recovery (MTMC) is safest as an auxiliary feature (vehicle view) at the level of "automatically suggested route + confidence".

### 7.4 Evaluation Plan (Proposal Metrics Retained)
1. **Re-ID performance itself:** Rank-1, Recall@5 and mAP on GT tracklets. Compare image → tracklet, track → track, single vs multi-frame, and with vs without time prior. Use the `exp4c` protocol as is.
2. **Full pipeline performance:** search the detected-tracklet gallery with the same queries. Predicted tracklets are linked to GT by "majority vote within the GT interval" (`exp5a`). Report the gap between the two results as an error decomposition.
3. **Sighting decision:** set the threshold and the "Not found" criterion on S02 only, and apply them to S05 exactly once for reporting.
4. **Optional:** cross-camera association IDF1, route recall/precision.
5. **Tracking evaluation criterion:** IoU 0.3 (or 0.5 after box-size calibration), GT-masked. State the reason in the final report.
6. **Evaluation on all S05 frames:** these experiments already evaluate on all of S05 (19 cameras, about 74k frames). The final system is reported on the same basis.

### 7.5 Where SAM3 / SAM3.1 Fits
- **Not recommended** as the main detector/tracker: speed, the object cap and memory are all limiting.
- Possible uses
  - (a) Mask visualization of the short segment around a confirmed sighting in the demo
  - (b) Text-attribute search such as "red pickup truck", together with SAM3 open-vocabulary detection or CLIP text embeddings.
  - ~~(c) Background removal for Re-ID crops~~: excluded because tests showed no effect or a drop (mAP −0.01 to −0.05) (§9.3.4).
- Settings when used
  - `max_num_objects` 32 or more, `batched_grounding_batch_size` 2–4.
  - Set `evict_cached_frame_outputs=True` in propagation requests and `offload_video_to_cpu=True` at session start.
  - Compute boxes from the largest connected component of the mask.
  - Process long videos in 300-frame chunks with a 30-frame overlap and IoU stitching.
  - Script implementing all of the above settings: `poc-sam/arch_d_sam3_search.py` (§9.6). Standalone text-prompt test: `poc-sam/sam_video_prompt.py`.

### 7.6 Engineering Checklist
- [ ] Rebuild on a **Python 3.12 environment**, or, without SAM, Python 3.14 + NumPy 2.3.3 or later (§1.3, `numpy-bug.md` §6). Check new environments with `python -I elision_check.py`. The experiment environment of this report is restored with `environment.yml` + `setup_env.sh` (`README.md`). Contents: torch 2.10 + cu128, ultralytics, transformers; NumPy 1.26.4 on 3.12 (sam3 requires `numpy<2`), 2.3.3 or later on 3.14. Install Ultralytics with automatic dependency installation disabled or with `--no-deps`, so that the opencv and numpy versions are not changed.
- [ ] Wrap heavy jobs with the `run_safe.sh` approach (cgroup memory cap) and `set_per_process_memory_fraction` (VRAM cap)
- [ ] Before long experiments, turn on GPU state logging (`gpu_watch.sh`) and check clock and temperature. This laptop hits 87°C thermal throttling within 30 s of full load, so ensure cooling (§0, §2.1)
- [ ] Always stream video frame by frame. Do not use the sam3 cv2 loader, which loads the whole video into memory as float32; use a frame folder and an asynchronous loader instead.
- [ ] Decide how the team shares the Hugging Face token for gated models (sam3, DINOv3)

### 7.7 Proposed Schedule Adjustment (the Proposal's "11/1–20 Re-ID Improvement" Stage)
| Period | Tasks |
|---|---|
| 11/3–11/9 | Freeze the pipeline: YOLO26x + BoT-SORT, filtering, crop selection. Build full indexes for S02 and S05 (tracklets + vehicle view). Gradio MVP (photo upload → top results per camera). Move to the Python 3.12 environment. |
| 11/10–11/20 | Advanced Re-ID fine-tuning (§7.2), time-based re-ranking after confirmation, calibration of the threshold and "Not found" (S02) |
| 11/21–12/3 | Full quantitative evaluation on S05 (both GT and detected tracks), error analysis (same model and color, occlusion, small vehicles). Optionally, automatic route recovery. |
| 12/4–12/18 | Demo (confirm → re-rank → timeline map), report, presentation |

---

## 8. Reproduction and Result Files

```bash
cd experiments            # environment: ./setup_env.sh (environment.yml → ../envs/research-py312, .venv and .env312 links)
# Experiments 1 and 3 (SAM) run in ../poc-sam
(cd ../poc-sam && ./run_safe.sh 18G logs/x.log .venv/bin/python exp1_sam_clip.py --version sam3.1 --scen S02 --cam c009 --max-obj 32 --batch 2)
(cd ../poc-sam && .env312/bin/python exp1_compare.py --scen S02 --cam c009 --ranges 1-90 1-300)
# Experiment 2: YOLO + ByteTrack (all cameras)
./run_safe.sh 10G logs/x.log .venv/bin/python exp2_yolo_bytetrack.py --scen S02 --imgsz 640 --tag yolo26x_640_bytetrack
# Experiment 3: SAM3.1 chunks + stitching (../poc-sam)
(cd ../poc-sam && GPU_FRACTION=0.85 ./exp3_run_chunks.sh S02 c009 300 30 1110 && .env312/bin/python exp3_stitch.py --bytetrack results/exp2_tracks/yolo26x_640_bytetrack)
# Experiment 4: GT crops → embeddings → Re-ID evaluation → linear adaptation
.venv/bin/python exp4a_extract_crops.py --scen S01 S02 S03 S04 S05
.venv/bin/python exp4b_embed.py --scen S02 S05 --models clipreid_pt_c05 siglip2_reid clip_b16 dinov2_b
.env312/bin/python exp4c_eval_reid.py --models clipreid_pt_c05 siglip2_reid clip_b16 --tag gt
.venv/bin/python exp4d_adapt.py --backbone clipreid_pt_c05
# Experiment 5: filtering and GT linking → predicted crops → image search → cross-camera association → route evaluation
.env312/bin/python exp5a_filter_map.py --scen S05
.env312/bin/python exp4a_extract_crops.py --scen S05 --k 5 --source results/exp2_tracks/yolo26x_640_bytetrack_filtered --min-len 0 --out cache/crops_pred
.venv/bin/python exp4b_embed.py --crops cache/crops_pred --scen S02 S05 --models clipreid_pt_c05 siglip2_reid
.env312/bin/python exp5b_pipeline_eval.py --val S02 --test S05
.env312/bin/python exp5c_mtmc_cluster.py --val S02 --test S05 --model siglip2_reid
.env312/bin/python exp5d_route_eval.py --model siglip2_reid
# Speed re-measurement and full S05 re-run (starts automatically once the GPU is idle and below 75°C; logs the GPU state per step)
./gpu_watch.sh logs/gpu_watch.log &   # keep running separately
./rerun_unthrottled.sh && ./rerun_part2.sh && .env312/bin/python bench_summary.py
# §9 comparison of alternatives (per-stage queues)
./alt_run_c1.sh; ./alt_run_gpu2.sh; ./alt_run_gpu3.sh; ./alt_run_gpu4.sh; ./alt_run_dinov3.sh
```

| File | Contents |
|---|---|
| `../poc-sam/results/exp1_*.json`, `exp1_compare_S02_c009.json` | SAM vs YOLO clip comparison (speed, VRAM, metrics) |
| `results/exp2_tracks/yolo26x_640_bytetrack/*.npy`, `exp2_mtsc_summary.json` | Per-camera tracks, single-camera tracking metrics |
| `../poc-sam/results/exp3_stitch_S02_c009.json` | Chunk stitching comparison |
| `results/exp4_reid_gt_final_S02_S05.json`, `exp4_reid_gt_siglip_S02_S05.json`, `exp4d_adapt_*.json` | Full GT-tracklet Re-ID results |
| `results/exp5a_*`, `exp5b_pipeline_S02_S05.json`, `exp5c_mtmc_*.json`, `exp5d_route_*.json` | Pipeline, cross-camera association and route evaluation (all S05 frames) |
| `results/bench2_summary.json`, `logs/rerun_steps.log`, `logs/gpu_watch.log` | Speed re-measurement results and per-step GPU state (§2.1) |
| `numpy-bug.md`, `elision_repro.py`, `elision_check.py` | NumPy temporary elision bug analysis report and reproduction/check scripts |
| `results/*_np126bug.json` | Original results computed in the buggy environment, with wrong IDP (the corrected versions are the files without the suffix) |
| `alt1_detect_cache.py`, `alt2_track_offline.py`, `alt2b_tracker_speed.py` | §9 detector and tracker comparison (`results/alt2_det_tracker_grid*.json`, `results/alt/dets`, `results/alt/tracks`) |
| `alt3_reid_finetune.py`, `reid_models.py`, `weights/ft_*.pt` | Re-ID fine-tuning and all embedding models (`results/alt3_finetune_*.json`) |
| `alt4_matching.py`, `alt4_seg_crops.py`, `rerank.py` | Comparison of crop aggregation, background removal, re-ranking and time weighting (`results/alt4_matching_S02_S05*.json`) |
| `alt5_e2e_gallery.py`, `alt6_index_bench.py` | Overall architecture comparison and index benchmark (`results/alt5_e2e_S05_1000.json`, `results/alt6_index_bench.json`) |
| `arch_lib.py`, `arch_a~c_*.py`, `../poc-sam/arch_d_sam3_search.py` | Per-architecture scripts (§9.6) |
| `../poc-v2/` (`core.py`, `build_index.py`, `app.py`, `help_text.py`, `evaluate_index.py`, `environment.yml`, `requirements.lock.txt`, `setup_env.sh`, `README.md`, `PIPELINE.md`) | Gradio demo of the recommended architecture and its dedicated environment (§9.7) |
| `environment.yml`, `setup_env.sh`, `patches/`, `env-legacy-py314.md` | Files for restoring the experiment environment (Python 3.12 + NumPy 1.26.4, shared with poc-sam) and a record of the environment used at experiment time |
| `logs/alt/steps.log`, `logs/gpu_watch_alt.log`, `logs/gpu_watch_dinov3.log` | Per-step records and GPU state of the §9 GPU jobs |
| `results/figures/retrieval_*.jpg` | Retrieval example figures (1 query + top 5, green = correct match / red = wrong) |
| `cache/crops_gt`, `cache/crops_pred` | Crops and embeddings (about 1.5 GB) |
| `logs/*.log`, `logs/*.mon` | Run logs, GPU/RAM monitoring records |

**Limitations:** SAM was compared on a single clip (S02 c009) only. The YOLO/ByteTrack hyperparameters and filter criteria in §2–§6 were not tuned. Speed may vary with the cooling state of this laptop (thermal throttling) (§2.1). SigLIP2-ReID carries a risk of training-data contamination.

---

## 9. Architecture Evaluation and Comparison of Alternatives

This section **re-validates the §7.1 architecture against per-stage alternatives**.
- Diagrams are in Mermaid format and render on GitHub and in `results/REPORT.html` (the VS Code preview requires a Mermaid extension).
- Scripts for each candidate architecture are listed in §9.6.

### 9.1 Evaluation Method
- **Samples** (a subset is used instead of reprocessing the full videos)
  - Detector and tracker comparison: S02 4 cameras × first 600 frames + S05 6 cameras (c010, c016, c020, c025, c029, c033) × first 1000 frames
  - Overall architecture comparison: S05 19 cameras × first 1000 frames (100 s)
  - Re-ID comparison: previously extracted GT crops (S02, all of S05, training scenarios S01, S03, S04)
- **Decision rule:** decide on S02, report on S05. If the accuracy difference is small, choose the faster and simpler option with fewer license restrictions.
- **Metrics**
  - Tracking: GT-masked IDF1, ID switches, predicted IDs per GT track (track breaks)
  - Re-ID: Rank-1, Recall@5, mAP
  - Overall architecture: Rank-1, P@10, **camera recall@K** (fraction of the cameras the vehicle actually passed through that are found within the top K). The most important metric for the demo.
  - Cost: fps, VRAM, query latency
- **Measurement conditions:** accuracy was evaluated in the Python 3.12 environment. The tracking grid (§9.3.1 and §9.3.2), however, was computed in the Python 3.14 + NumPy 1.26.4 environment that has ultralytics; it was re-run in a Python 3.14 + NumPy 2.5.4 environment, and the reported metrics were confirmed to be identical (`numpy-bug.md` §7). Speed was measured with the GPU power cap lifted and no other processes running.

### 9.2 Current Architecture and Evaluation

```mermaid
flowchart LR
  subgraph OFF["Offline indexing (once per camera)"]
    V["CCTV video"] --> D["Detection<br/>YOLO26x 640"] --> T["Single-camera tracking<br/>ByteTrack"] --> F["Track filter<br/>length, ROI, stationary vehicles"]
    F --> C["3–5 crops"] --> R["Vehicle Re-ID<br/>CLIP-ReID (VeRi)"] --> A["Tracklet embedding<br/>box-size weighted mean"] --> I[("Tracklet index<br/>numpy")]
    GT["Training-scenario GT (S04)"] --> P[("Camera-pair<br/>travel-time range")]
  end
  subgraph ON["Online search"]
    Q["User photo"] --> QE["Re-ID embedding"] --> S["Cosine search<br/>top K"] --> U{"User confirmation"}
    U -->|"1 sighting confirmed"| RR["Push out-of-range candidates down"] --> TL["Timeline and map"]
  end
  I --> S
  P --> RR
```

**Evaluation summary** (rationale in §9.3 and §9.4)

| Stage | Current choice | Verdict | Key rationale |
|---|---|---|---|
| Detection | YOLO26x 640 | **Keep** (alternative given) | With the same tracker, D-FINE-X and RF-DETR give IDF1 +2 pp but are 2.7–3.4× slower |
| Tracking | ByteTrack | **Replace → BoT-SORT** | At no extra cost, IDF1 0.961→0.984 (S02), 0.929→0.946 (S05); breaks 1.21→1.13 |
| Re-ID | CLIP-ReID, pretrained as is | **Replace → backbone fine-tuning** | S05 image search mAP 0.322→0.413 (CLIP-ReID). Fine-tuned SigLIP2-B reaches 0.685, above SigLIP2-ReID (0.676), whose training data is undisclosed |
| Crops and aggregation | Box-size weighted mean | **Keep** | Quality weighting and background removal both give no effect or are worse |
| Matching | Cosine | **Keep** (re-ranking optional) | k-reciprocal gives mAP +4–8% on pretrained models, but only mAP +0.02, R1 −0.01 on the recommended model |
| Time prior | Remove out-of-range | **Keep conditionally** | Large effect on weak Re-ID, harmful for strong Re-ID. Applied only after user confirmation |
| Index | numpy | **Keep** | 0.1 ms per query at 2.6k entries, still 12 ms at 1M. FAISS HNSW beyond that |
| Overall architecture | Tracklet gallery | **Extend → tracklet list + vehicle (cluster) view** | With the recommended Re-ID, camera recall@10 0.822→0.871, R1 0.777→0.807 |

### 9.3 Per-Stage Comparison of Alternatives

#### 9.3.1 Detectors (Tracker Fixed to BoT-SORT)
| Detector | License | Detection recall (score ≥ 0.25) S02 / S05 | Detections per frame | IDF1 S02 / S05 | Speed (batch 8, incl. decoding) | VRAM |
|---|---|---|---|---|---|---|
| **YOLO26x 640 (current)** | AGPL-3.0 | 0.993 / 0.994 | 11.8 / 15.4 | 0.984 / 0.946 | **83 fps** | 0.5 GB |
| YOLO26m 640 | AGPL-3.0 | 0.991 / 0.985 | 11.0 / 14.6 | 0.978 / 0.938 | 88 fps | |
| RT-DETR-x + NMS | AGPL-3.0 (Ultralytics) | 0.991 / 0.998 | 17.7 / 21.5 | 0.990 / 0.955 | 53 fps | 0.6 GB |
| **D-FINE-X (Obj365→COCO) + NMS** | Apache-2.0 | 0.997 / 0.999 | 26.8 / 26.7 | **0.991 / 0.969** | 24.6 fps | 0.8 GB |
| RF-DETR-B + NMS | Apache-2.0 | 0.993 / 0.998 | 15.1 / 19.0 | 0.990 / 0.968 | 30.8 fps | 0.3 GB |
| AIC-provided Mask R-CNN (ByteTrack) | – | 0.984 / 0.988 | 20.1 / 25.8 | 0.906 / 0.864 | – | – |
| OWLv2-B ("a photo of a car", reference) | Apache-2.0 | – | 139 | – | 5.4 fps | 1.0 GB |

- **DETR-family detectors must not be used without NMS.** Without NMS, duplicate boxes remain and IDF1 with ByteTrack plunges to 0.66–0.80. With NMS (IoU 0.6), they perform best.
- D-FINE-X and RF-DETR-B reach **2.2–2.3 pp higher IDF1** than YOLO26x on S05 and have fewer license restrictions, but they are 2.7–3.4× slower.
- **Decision:** keep YOLO26x for the demo and PoC. Switch to **D-FINE-X + NMS** if the difference in total processing time (detection alone on the full data: about 26 min for YOLO26x vs about 87 min for D-FINE-X) is acceptable or if the license becomes an issue. In code, a single `--detector` option swaps the detector.
- Open-vocabulary detectors (OWLv2, SAM3) are useful for text search such as "red pickup truck". However, they output 139 low-quality boxes per frame and run slowly at 5 fps, so they are unsuitable as the default detector.

#### 9.3.2 Trackers (Detection Fixed to YOLO26x; Offline Run; No GMC Because the Cameras Are Static)
| Tracker | IDF1 S02 / S05 | ID switches S02 / S05 | Predicted IDs per GT track (S05) | CPU time |
|---|---|---|---|---|
| ByteTrack (current) | 0.961 / 0.929 | 19 / 49 | 1.21 | 0.95 ms/frame |
| **BoT-SORT** | **0.984 / 0.946** | 15 / 29 | **1.13** | **0.91 ms/frame** |
| BoT-SORT + Re-ID (online, detector features) | 0.977 / 0.948 | | | 20 fps for the whole online run (about 47 fps with Re-ID off) |
| OC-SORT | 0.961 / 0.935 | | | 1.69 ms |
| Deep OC-SORT (without Re-ID) | 0.962 / 0.930 | | | 1.61 ms |
| FastTrack | 0.974 / 0.946 | | | 1.18 ms |
| TrackTrack | 0.983 / 0.938 | 1 / 21 | 1.12 | 1.07 ms |
| AIC-provided TC (Mask R-CNN, 1st in AIC 2018) | 0.915 / 0.906 | 14 / 58 | 1.36 | – |
| AIC-provided DeepSORT / MOANA (Mask R-CNN) | 0.879 / 0.951, 0.835 / 0.801 | | | – |

- **Decision: replace ByteTrack with BoT-SORT.**
  - Same CPU cost (under 1 ms per frame, at most 1/20 of detection).
  - On S05: IDF1 +1.7 pp, 40% fewer ID switches, track breaks 1.21 → 1.13.
  - Fewer track breaks mean that one vehicle's correct match is split into fewer entries in the Re-ID gallery. These breaks were the main cause of the 25–38% drop in detection-gallery mAP in §6.1.
- BoT-SORT gives the most consistently high performance across detectors (0.990 / 0.955–0.969 even with DETR-family + NMS).

#### 9.3.3 Re-ID Backbones (GT Tracklets, Image → Tracklet Box-Size Weighted Mean, R1 / R5 / mAP)
| Model | Type | Training data | S02 | **S05 (held-out)** | Throughput |
|---|---|---|---|---|---|
| DINOv2-B (GeM) | Generic | LVD-142M | 0.084 / 0.202 / 0.089 | 0.233 / 0.381 / 0.062 | 182 img/s |
| DINOv3-S/16 (CLS, 2025) | Generic | LVD-1689M | 0.238 / 0.311 / 0.164 | 0.469 / 0.571 / 0.155 | 499 img/s |
| DINOv3-B/16 (CLS, 2025) | Generic | LVD-1689M | 0.333 / 0.618 / 0.306 | 0.505 / 0.625 / 0.209 | 386 img/s |
| DINOv3-B/16 (CLS + patch mean) | Generic | LVD-1689M | 0.318 / 0.596 / 0.291 | 0.501 / 0.623 / 0.204 | 381 img/s |
| DINOv3-B/16 (GeM) | Generic | LVD-1689M | 0.158 / 0.318 / 0.145 | 0.429 / 0.556 / 0.135 | 403 img/s |
| DINOv3-L/16 (CLS, bf16) | Generic | LVD-1689M | 0.376 / 0.720 / 0.397 | 0.489 / 0.634 / 0.258 | 215 img/s |
| CLIP ViT-B/16 | Generic | WIT-400M | 0.196 / 0.362 / 0.224 | 0.268 / 0.436 / 0.114 | 391 img/s |
| PE-Core-B16 (2025) | Generic | MetaCLIP | 0.536 / 0.849 / 0.507 | 0.568 / 0.706 / 0.288 | about 390 img/s |
| **SigLIP2-B/16 (2025)** | Generic | WebLI | 0.682 / 0.933 / 0.686 | **0.597 / 0.766 / 0.410** | about 300 img/s |
| CLIP-ReID (current) | Vehicle Re-ID | VeRi-776 | 0.678 / 0.949 / 0.710 | 0.568 / 0.720 / 0.322 | 329 img/s |
| CLIP-ReID + linear projection (§5.5) | Vehicle + adaptation | + S01, S03, S04 | 0.749 / 0.960 / 0.768 | 0.500 / 0.694 / 0.316 | |
| **CLIP-ReID + backbone fine-tuning** | Vehicle + adaptation | + S01, S03, S04 | 0.836 / 0.982 / 0.831 | **0.661 / 0.797 / 0.413** | 329 img/s |
| DINOv3-B + backbone fine-tuning | Generic + adaptation | + S01, S03, S04 | 0.767 / 0.978 / 0.757 | 0.740 / 0.850 / 0.487 | 371 img/s |
| **SigLIP2-B + backbone fine-tuning** | Generic + adaptation | + S01, S03, S04 | 0.929 / 0.996 / 0.936 | **0.803 / 0.912 / 0.685** | about 300 img/s |
| SigLIP2-ReID ⚠️ (reference) | Vehicle Re-ID | Undisclosed | 0.924 / 0.993 / 0.911 | 0.772 / 0.893 / 0.676 | 166 img/s |

- **The generational gap among generic models is large.** The 2025 model SigLIP2-B reaches S05 mAP 0.410 without training, above the vehicle-specific CLIP-ReID (0.322), whereas DINOv2 and OpenAI CLIP reach only 0.06–0.11.
- **DINOv3 (2025) improves substantially over DINOv2 but stays below language-aligned models of the same size (SigLIP2, PE-Core).**
  - At ViT-B, its S05 mAP of 0.209 is more than 3× that of DINOv2-B (0.062) but below SigLIP2-B (0.410) and PE-Core-B (0.288). Even ViT-L, 3.5× larger, reaches only 0.258.
  - CLS pooling works best. The linear-probe scheme of the DINOv3 paper (CLS + patch mean) makes no difference, and GeM drops sharply.
  - ViT-L overflows its activations in fp16, turning every embedding into NaN, so it must run in bf16 (handled in `reid_models.py`). ViT-S/B give the same results in fp16 as in fp32 (cosine 0.9999).
- **Training only a linear projection does not generalize, but training the backbone does.**
  - Training data: 184 vehicles and 7.7k crops from the CityFlow training scenarios
  - Trained layers: the last 4 blocks and the output head. 3–4 GB of VRAM on the laptop GPU; 15–20 min for 15 epochs
  - CLIP-ReID goes from S05 mAP 0.322 → 0.413 (+28%) and SigLIP2-B from 0.410 → **0.685 (+67%)**, surpassing SigLIP2-ReID (0.676), whose training data is undisclosed.
  - Because S04 and S05 share cameras (§1.1), part of the S05 gain may come from "adaptation to the same cameras". However, on S02, which shares no cameras, CLIP-ReID still rises 0.710 → 0.831 and SigLIP2-B 0.686 → 0.936.
  - DINOv3-B (CLS, selected on S02) was trained with the same settings: S05 mAP 0.209 → 0.487 (+133%). This is higher than fine-tuned CLIP-ReID (0.413) but below fine-tuned SigLIP2-B (0.685). On S02, the decision basis, the scores are 0.757 vs 0.936. Training took about 12 min for 15 epochs with 2.6 GiB of VRAM.
- **Decision: adopt SigLIP2-B + backbone fine-tuning as the default Re-ID** (`ft_siglip2b_s134`). Rationale:
  1. It is trained only on public data (the CityFlow training scenarios), so the data provenance is clear.
  2. It is best on every S05 metric.
     - GT-tracklet image search mAP 0.685
     - Detection pipeline R1 / R5 / mAP 0.627 / 0.835 / 0.469 (CLIP-ReID 0.390 / 0.599 / 0.209)
     - Cross-camera association IDF1 0.35–0.36 (CLIP-ReID 0.19)
     - Route precision 0.68
  3. The threshold set on S02 gives F1 0.516 on S05, far more stable than the other models (0.03–0.35), so it can be used for the "Not found" decision.
  4. Training finishes within 20 min on the laptop.
  - CLIP-ReID starts from a good point thanks to VeRi pretraining, but its ceiling after fine-tuning is low (0.413).
  - DINOv3 is below SigLIP2-B both pretrained (0.209) and after fine-tuning (0.487), and it requires a separate license (DINOv3 License) and access approval, so it is not adopted.
  - DINOv3-L was not fine-tuned: at the same size (B), the gap to SigLIP2-B remains large after fine-tuning (0.487 vs 0.685), and ViT-L is 3.5× larger with about half the throughput (215 img/s).

#### 9.3.4 Crop Selection and Aggregation
| Method | CLIP-ReID S02 / S05 mAP | SigLIP2-ReID S02 / S05 mAP |
|---|---|---|
| Simple mean | 0.688 / 0.298 | 0.881 / 0.618 |
| **Box-size weighted mean (current)** | **0.710 / 0.322** | **0.911 / 0.676** |
| Quality weighting (size × edge truncation × sharpness) | 0.700 / 0.317 | 0.908 / 0.670 |
| Background-removed crops via YOLO26x-seg | 0.660 / 0.312 | 0.868 / 0.625 |

- **Decision: keep the box-size weighted mean.**
  - A more elaborate quality score gave no gain.
  - Removing the background actually lowers performance (−0.01 to −0.05), presumably because parts of the vehicle body are cut off at the mask boundary and context such as the road and surroundings is lost.
- With the recommended model (fine-tuned SigLIP2-B), background removal also lowers S02 / S05 mAP from 0.936 / 0.685 → 0.902 / 0.633.
- Accordingly, using SAM3 masks for this purpose (§7.5 (c)) is **removed from the recommendations**.

#### 9.3.5 Matching Post-Processing (Image → Tracklet, Hyperparameters Selected on S02)
| Method | CLIP-ReID S05 mAP | SigLIP2-ReID S05 mAP | Cost |
|---|---|---|---|
| Cosine (current) | 0.322 | 0.676 | 1 matrix multiplication |
| mean-centering | 0.326 | 0.675 | Negligible |
| αQE (k=3) | 0.324 | 0.691 | 2 searches |
| DBA (k=2–3) | 0.327 | 0.699 | 1 pass at index build time |
| k-reciprocal (k1=10, λ=0.6) | **0.349** | **0.705** | N×N computation for gallery size N |

With fine-tuned models (S05 R1 / mAP), the gain shrinks and a trade-off between Rank-1 and mAP appears.

| Method | Fine-tuned CLIP-ReID | Fine-tuned SigLIP2-B |
|---|---|---|
| Cosine | 0.661 / 0.413 | 0.803 / 0.685 |
| αQE | 0.669 / 0.429 | **0.806 / 0.701** |
| DBA | 0.675 / 0.424 | 0.798 / 0.705 |
| k-reciprocal | 0.648 / 0.434 | 0.791 / 0.705 |

- **Decision: cosine by default, re-ranking as an option (`--rerank`).**
  - On pretrained models, k-reciprocal raises mAP by 4–8%.
  - On the recommended model (fine-tuned SigLIP2-B), however, mAP gains +0.02 while Rank-1 drops by 0.01.
  - Demo users look at the top few results first, so Rank-1 and R5 matter more. This trade-off is therefore not worth adopting as the default.
- On weak features such as generic CLIP there was no effect at all (0.114 → 0.113).
- In short, **the gain from post-processing shrinks as the Re-ID model gets stronger.** The time prior (§9.3.6) shows the same trend.

#### 9.3.6 Time Prior (Track → Track, S05 mAP / R1)
| Method | CLIP | CLIP-ReID | SigLIP2-ReID |
|---|---|---|---|
| None | 0.120 / 0.309 | 0.342 / 0.621 | **0.708** / 0.803 |
| **Remove out-of-range (current)** | **0.224 / 0.405** | **0.427 / 0.646** | 0.618 / **0.850** |
| KDE weighting of scores (λ chosen by splitting S04 in half) | 0.143 / 0.277 | 0.387 / 0.582 | 0.673 / 0.808 |

- The effect of time information is **inversely related to Re-ID performance**. The recommended model (fine-tuned SigLIP2-B) follows the same trend: without a time prior, mAP 0.714 / R1 0.837; with out-of-range candidates removed, mAP 0.632 / R1 0.868.
- Out-of-range removal always raises Rank-1, but on strong models it also cuts off correct matches on routes not present in S04, which lowers mAP.
- KDE weighting did not deliver the expected effect, because the distribution learned from the 71 vehicles of S04 does not generalize well to S05.
  - On the mid-performance fine-tuned DINOv3-B, however, KDE was best (S05 mAP: none 0.518, range removal 0.552, KDE 0.563). This is consistent with the inverse relation between the effect of time information and Re-ID performance.
- **Decision**
  1. Apply the time prior **only after the user confirms one sighting** ("A + user confirmation" in §9.4).
  2. Do not apply the time prior to the automatic results before confirmation.
  3. Retest KDE weighting once more training data is available (all of S01, S03, S04 and future scenarios).

#### 9.3.7 Search Index (CPU, Mean over 100 Queries, Python 3.14 + NumPy 2.5.4 (OpenBLAS), Measured with No Other Jobs)
| Gallery | numpy (current) | FAISS Flat | FAISS IVF-Flat (build time, recall@10) | FAISS HNSW32 (build time, recall@10) |
|---|---|---|---|---|
| Real S05 tracklets 2,640 × 1280 | 0.10 ms | 1.68 ms | Not applicable (too little data) | 0.022 ms (0.4 s, 1.000) |
| 100k × 512 (synthetic, based on real embeddings) | 0.52 ms | 2.41 ms | 0.27 ms (12 s, 0.994) | 0.034 ms (3.7 s, 1.000) |
| 1M × 512 (synthetic, based on real embeddings) | 11.86 ms | 27.30 ms | 0.23 ms (264 s, 1.000) | 0.28 ms (21 s, 0.992) |

※ The first measurement was taken in the NumPy 1.26.4 environment built without BLAS, which overestimated the numpy times by 25–70× (2.55 / 34.99 / 415.11 ms). recall@10 is identical in both measurements (`numpy-bug.md` §7; original: `results/alt6_index_bench_np126noblas.json`).

- **Decision: keep numpy.** At the current gallery size (a few thousand entries) a query takes 0.1 ms, and even at 1M entries 12 ms, which is sufficient for interactive search.
- Beyond 1M entries or under many concurrent queries (service stage), switch to **FAISS HNSW**: 0.03–0.3 ms per query while keeping recall@10 at 0.99 or higher.
- At 1M entries, IVF is similar to HNSW in query speed and recall, but index building takes 12× longer (264 s vs 21 s), so it offers little benefit.
- FAISS Flat is slower than numpy for single queries, so there is no reason to use it.
- Vector DBs (Milvus, Qdrant, etc.) are to be considered at a service stage with many concurrent users.

### 9.4 Overall Architecture Alternatives

```mermaid
flowchart TB
  subgraph A["A. Tracklet gallery (current architecture)"]
    A1["Detection"] --> A2["Tracking"] --> A3["Track filter"] --> A4["Tracklet embedding<br/>(3–5 crops)"] --> A5[("Tracklet index")] --> A6["Photo → top-K sightings"]
  end
  subgraph B["B. Detection gallery (no tracking)"]
    B1["1 fps sampling"] --> B2["Detection"] --> B3["Embedding per detection"] --> B4[("Detection index<br/>26× the size of A")] --> B5["Photo → top K<br/>(merge same camera within 2 s)"]
  end
  subgraph C["C. Cluster-first (AIC-style MTMC + search)"]
    C1["Tracklets from A"] --> C2["Cross-camera clustering<br/>appearance + time + no same-camera overlap"] --> C3[("Vehicle (cluster) index<br/>multi-view mean embedding")] --> C4["Photo → top-K vehicles<br/>each vehicle = full route"]
  end
  subgraph D["D. SAM3.1-centric"]
    D1["300-frame chunks"] --> D2["SAM3.1 text prompt<br/>'car' segmentation and tracking"] --> D3["Stitch chunks by IoU"] --> D4["Mask-box tracklets"] --> D5[("Tracklet index")] --> D6["Photo → top K"]
  end
```

**Measurements** (S05 19 cameras × first 1000 frames. Query photos are GT-tracklet crops; the query camera is excluded from the gallery)

| Re-ID | Architecture | Gallery entries | R1 | Camera recall@10 | Camera recall@50 | Query time |
|---|---|---|---|---|---|---|
| CLIP-ReID (pretrained) | A tracklets (current) | 663 | 0.501 | 0.468 | 0.762 | 0.86 ms |
| CLIP-ReID (pretrained) | A + user confirmation + time re-ranking ※ | 663 | 0.651 | 0.554 | 0.763 | 0.73 ms |
| CLIP-ReID (pretrained) | B detections (1 fps) | 17,361 | 0.437 | 0.316 | 0.508 | 1.01 ms |
| CLIP-ReID (pretrained) | **C clusters (per vehicle)** | 318 | 0.504 | 0.633 | 0.890 | 0.22 ms |
| CLIP-ReID (pretrained) | A + expanding the cluster of the confirmed sighting | 663 | 0.501 | 0.501 | 0.778 | – |
| **SigLIP2-B fine-tuned (recommended)** | A tracklets (current) | 663 | 0.777 | 0.822 | 0.951 | 0.13 ms |
| **SigLIP2-B fine-tuned (recommended)** | A + user confirmation + time re-ranking ※ | 663 | 0.869 | 0.751 | 0.805 | 0.30 ms |
| **SigLIP2-B fine-tuned (recommended)** | B detections (1 fps) | 17,361 | 0.663 | 0.565 | 0.849 | 0.57 ms |
| **SigLIP2-B fine-tuned (recommended)** | **C clusters (per vehicle)** | 506 | 0.807 | 0.871 | 0.964 | 0.09 ms |
| **SigLIP2-B fine-tuned (recommended)** | A + expanding the cluster of the confirmed sighting | 663 | 0.777 | 0.826 | 0.953 | – |
| SigLIP2-ReID ⚠️ | A tracklets (current) | 663 | 0.746 | 0.783 | 0.921 | 0.09 ms |
| SigLIP2-ReID ⚠️ | A + user confirmation + time re-ranking ※ | 663 | 0.831 | 0.712 | 0.781 | 0.10 ms |
| SigLIP2-ReID ⚠️ | B detections (1 fps) | 17,361 | 0.646 | 0.562 | 0.841 | 0.56 ms |
| SigLIP2-ReID ⚠️ | **C clusters (per vehicle)** | 348 | 0.800 | 0.852 | 0.949 | 0.12 ms |
| SigLIP2-ReID ⚠️ | A + expanding the cluster of the confirmed sighting | 663 | 0.746 | 0.788 | 0.921 | – |

※ Upper bound assuming that the user confirms one correct sighting. The confirmed sighting moves to rank 1, so R1 is higher than it would be in practice. Camera recall actually decreases because out-of-range candidates are pushed down (§9.3.6).

| Architecture | Throughput (gallery build) | Characteristics |
|---|---|---|
| A tracklets | about 44 fps (YOLO26x + BoT-SORT) + embedding | Modular, so each stage is easy to replace and evaluate |
| B detections | With 1 fps sampling, detection drops to 1/10, but embedding grows 26× | Simplest to implement, but parked vehicles re-enter the gallery every 1 s |
| C clusters | A + clustering (a few seconds of CPU) | Shows routes directly, but wrongly merged clusters are hard for the user to undo |
| D SAM3.1 | 2–2.9 fps (§2.1, 1/15–1/20 of A) | Pixel-level masks. Object cap of 32, VRAM 16–20 GB |
| E AIC-style global MTMC (BOE etc.) | – (literature) | Requires zone (entry/exit zone) definitions, camera links and ensemble Re-ID. S06 IDF1 about 0.84 |
| F Streaming microservices (NVIDIA Metropolis/DeepStream MTMC) | Real time | Operational burden of Kafka and Kubernetes. Out of project scope |

- **B is clearly below A in every comparison.** Camera recall@10 drops 0.468 → 0.316 with CLIP-ReID and 0.822 → 0.565 with the recommended model.
  - The top results fill up with other frames of the same sighting. P@10 is high, but the hits are mostly duplicates.
  - Without multi-frame aggregation, embedding quality is also lower (same reason as the K=1 result in §5.2).
- **C has the highest camera recall**: CLIP-ReID 0.633, SigLIP2-ReID 0.852, recommended model 0.871. Its R1 of 0.807 is also higher than A (0.777).
  - Cluster embeddings averaged over several camera viewpoints match the query photo better.
  - However, when a cluster is wrongly merged, wrong sightings come along with it. Route precision is 0.30–0.54 (§6.3).
- A hybrid that only adds "expanding the cluster of the confirmed sighting" to A's ranking had almost no effect (+0.00 to 0.03). C leads, therefore, not because it expands the results but because the cluster embedding itself is a better match target.
- D is in the same class as A in accuracy, but speed, the object cap and VRAM constraints rule it out for gallery construction (§2, §3).
- E and F offer no benefit relative to their cost within the scope of this project.
  - E requires zones to be defined manually for every camera and a competition-grade Re-ID ensemble.
  - F is designed for real-time operation, whereas this project searches recorded video.

### 9.5 Final Decision: Revised Architecture (v2)

```mermaid
flowchart LR
  subgraph OFF["Offline indexing (once per camera)"]
    V["CCTV video"] --> D["Detection YOLO26x 640<br/>(D-FINE-X + NMS if accuracy or license comes first)"]
    D --> T["Tracking BoT-SORT<br/>(no GMC, no Re-ID)"] --> F["Track filter<br/>length, ROI, stationary vehicles"] --> C["3–5 crops"]
    C --> R["Re-ID: SigLIP2-B<br/>fine-tuned on CityFlow training scenarios"] --> A["Tracklet embedding<br/>box-size weighted mean"]
    A --> I1[("Tracklet index<br/>numpy · FAISS HNSW at 1M+")]
    A --> CL["Cross-camera clustering<br/>average linkage τ=0.75 + camera-pair time"] --> I2[("Vehicle index<br/>multi-view mean embedding")]
    TR["Training GT S01, S03, S04"] --> R
    TR --> P[("Camera-pair travel time")]
    P --> CL
  end
  subgraph ON["Online search (Gradio)"]
    Q["User photo"] --> QE["Re-ID embedding"]
    QE --> S1["Sighting list<br/>top-K tracklets"]
    QE --> S2["Vehicle candidates<br/>top-K clusters = routes"]
    S1 --> U{"User confirmation"}
    S2 --> U
    U -->|"Sighting confirmed"| RR["Re-rank by camera-pair travel time"] --> TL["Timeline and map<br/>('Not found' if confidence is low)"]
  end
  I1 --> S1
  I2 --> S2
  P --> RR
```

**Decision log and rationale**

| Decision | Choice | Alternatives | Rationale (figures) |
|---|---|---|---|
| Tracker | **BoT-SORT** | ByteTrack, OC-SORT, TrackTrack, BoT-SORT + Re-ID, AIC TC/DeepSORT | Highest IDF1 (S05 0.946) and fewest track breaks (1.13) at no extra cost (0.91 ms/frame). Turning Re-ID on gives no improvement (0.948) and is 2.3× slower |
| Re-ID | **SigLIP2-B + fine-tuning** | CLIP-ReID (± fine-tuning), DINOv2, DINOv3 (± fine-tuning), CLIP, PE-Core, SigLIP2-ReID | Ranked 1st on every S05 metric using only public data. The S02 threshold still holds on S05 with F1 0.52 |
| Gallery unit | **Both tracklet and vehicle (cluster)** | Tracklets only (A), detections (B), SAM3.1 (D) | The vehicle view raises camera recall@10 0.822→0.871. The sighting list is kept so that wrongly merged clusters can be undone. B has a 26× larger gallery and a lower recall of 0.565 |
| Detector | **YOLO26x** (D-FINE-X optional) | YOLO26m, RT-DETR-x, D-FINE-X, RF-DETR-B, OWLv2 | D-FINE-X gives IDF1 +2.3 pp (S05) but is 3.4× slower. At project scale, speed and simplicity matter more. Replace with D-FINE-X (Apache-2.0) if the license (AGPL) becomes an issue |
| Time prior | **Only after user confirmation** | Always on (range removal), KDE weighting, none | With strong Re-ID, always applying it lowers mAP (0.714→0.632). Only relative to a confirmed sighting does it raise Rank-1 and route precision (route precision 0.44→0.68) |
| Matching post-processing | **Cosine** (re-ranking optional) | k-reciprocal, DBA, αQE, centering | On the recommended model mAP +0.02, R1 −0.01. Rank-1 matters more in the demo |
| Crops | **Box-size weighted, 3–5 crops** | Quality weighting, background removal (YOLO26-seg) | Quality weighting gives no gain; background removal −0.01 to −0.05 |
| Index | **numpy** (FAISS HNSW at 1M+) | FAISS Flat, IVF, HNSW, vector DB | 0.1 ms per query at the current scale, still 12 ms at 1M. HNSW beyond that (0.03–0.3 ms, recall 0.99 or higher) |
| SAM3 family | **Auxiliary only: text search and mask visualization** | Main tracker (D) | 2–2.9 fps, object cap, VRAM 16–20 GB. Also ineffective for background removal |

**Changes to the earlier recommendations resulting from these findings**
- §7.1 Architecture: ByteTrack → BoT-SORT; vehicle (cluster) view added
- §7.2 Re-ID: "fine-tuning on top of the CLIP-ReID baseline" → **SigLIP2-B fine-tuning** (effect confirmed by PoC)
- §7.3 Time prior: score weighting (KDE) → re-ranking by camera-pair travel-time range after user confirmation (KDE ineffective with the current data)
- §7.5 SAM: removing crop backgrounds with masks is dropped from the recommendations as ineffective

### 9.6 Per-Architecture Scripts
All four files use the same option scheme. Common parts are implemented in `arch_lib.py` and the Re-ID models in `reid_models.py`. A–C are in `experiments/` and D is in `poc-sam/`; the runtime is each folder's `.venv/bin/python` (set up with `setup_env.sh`).

| File | Architecture | Key options |
|---|---|---|
| `arch_a_tracklet_search.py` | A tracklet gallery (recommended list view) | `--detector`, `--tracker`, `--crops-per-tracklet`, `--confirm N`, `--rerank` |
| `arch_b_detection_search.py` | B detection gallery (no tracking) | `--sample-fps`, `--min-score`, `--merge-s` |
| `arch_c_cluster_search.py` | C cluster-first (recommended vehicle view) | `--tau` (per-model values selected on S02 are built in) |
| `../poc-sam/arch_d_sam3_search.py` | D SAM3.1-centric | `--prompt`, `--chunk`, `--overlap`, `--max-obj`, `--batch` |

**Common options**
- **Input:** `--scen S05 --cams c016 c017 ...` (dataset) or `--videos a.mp4 b.mp4 --offsets 0 12.5 --fps 10` (arbitrary videos), `--max-frames`
- **Query:** `--query photo.jpg` (multiple photos allowed)
- **Settings:** `--reid` (default `ft_siglip2b_s134`), `--time-prior pair|none`, `--topk`
- **Output:** `--out`, `--rebuild`

```bash
cd experiments
Q=cache/crops_gt/S05/c019/c019_332_308.jpg          # photo of S05 vehicle 332 taken at c019 (c019 is excluded from the gallery)
CAMS="--scen S05 --cams c016 c017 c018 c020 c021 --max-frames 400"
.venv/bin/python arch_a_tracklet_search.py $CAMS --query $Q --out results/arch_demo             # sighting list
.venv/bin/python arch_a_tracklet_search.py $CAMS --query $Q --out results/arch_demo --confirm 1  # confirm rank 1 and re-rank by time
.venv/bin/python arch_c_cluster_search.py  $CAMS --query $Q --out results/arch_demo             # vehicle (route) candidates
.venv/bin/python arch_b_detection_search.py $CAMS --query $Q --out results/arch_demo
(cd ../poc-sam && .venv/bin/python arch_d_sam3_search.py --scen S05 --cams c018 c020 --max-frames 150 --query ../experiments/$Q --out results/arch_demo)  # requires at least 16 GB of VRAM
```

- **Example run results** (commands above, 5 cameras × 400 frames, laptop GPU)
  - Architecture A: gallery built in 52 s (60 tracklets), query under 1 s. The top 3 (c020, c018, c021; scores 0.80 / 0.73 / 0.72) are all the correct vehicle; from rank 4 on, the scores drop 0.60 → 0.49. Figure: `results/figures/arch_a_demo_sheet.jpg`
  - Architecture C: returns as rank 1 a route that groups the same vehicle as c018 (21 s) → c020 (28 s) → c021 (29 s).
  - Architecture B: gallery built in 27 s (1,342 detections). Other frames from the same camera are mixed into the top results.
  - Architecture D: processing 2 cameras × 150 frames takes 228 s.
- **Result files:** `results/arch_demo/<arch>_results.json` (rank, camera, synchronized time, score, frame, box) and `<arch>_sheet.jpg` (query and top-K thumbnails). A chronological timeline is also printed to the console.
- **Gallery cache:** built galleries are saved as `.npz` in `--out`; with identical settings, later queries only embed the query photo.
- **No scripts were written for E (AIC-style) and F (streaming).**
  - E requires zone annotations drawn by hand for every camera. Moreover, C's clustering already includes its core elements (appearance + camera-pair travel time + no same-camera overlap).
  - F requires operational infrastructure such as Kafka and Kubernetes, which is beyond the scope of a course-project demo.

### 9.7 Gradio Demo (PoC of the Recommended Architecture)
A functional-verification demo that implements the recommended architecture of §9.5 as is resides in `poc-v2/`. Usage is described in `poc-v2/README.md`, and the data flow and how to add new videos in `poc-v2/PIPELINE.md`.
- **Environment:** dedicated conda environment `envs/demo-py312` (`poc-v2/.venv` is a link) (Python 3.12 + NumPy 2.5.4 + torch 2.10 cu128, the same ultralytics and transformers versions as the experiments + Gradio 6.31). SAM is not used, so there is no `numpy<2` constraint. Only official wheels are installed, which avoids BLAS-less builds. Restore with `./setup_env.sh` (`environment.yml`).
- **Components:** offline indexing CLI (`build_index.py`) + Gradio app (`app.py`). Photo upload or dataset vehicle selection → sighting list and vehicle candidates → "Not found" decision → user confirmation → camera-pair travel-time re-ranking → timeline and map → evidence frames.
- **Validation:** indexing S05 19 cameras × 1000 frames takes 5 min 27 s. On 96 dataset queries, the sighting list reaches R1 0.750 and camera recall@10 0.845, and the vehicle candidates reach camera recall@10 0.885. Mean search latency is 45 ms.

```bash
cd poc-v2
./setup_env.sh                                             # environment setup (one-time, about 8 GB)
.venv/bin/python build_index.py --scen S05 --max-frames 1000 --out index/S05_1000
.venv/bin/python app.py --index index/S05_1000             # http://localhost:7860
```

**References**
- AIC22 Track 1 BOE team (2nd place, IDF1 0.8437): [CVPRW 2022 paper](https://openaccess.thecvf.com/content/CVPR2022W/AICity/html/Li_Multi-Camera_Vehicle_Tracking_System_for_AI_City_Challenge_2022_CVPRW_2022_paper.html)
- Fraunhofer IOSB team (4th place): [publica](https://publica.fraunhofer.de/handle/publica/420035)
- Tran et al. (IDF1 0.8129): [CVPRW 2022](https://openaccess.thecvf.com/content/CVPR2022W/AICity/html/Tran_A_Robust_Traffic-Aware_City-Scale_Multi-Camera_Vehicle_Tracking_of_Vehicles_CVPRW_2022_paper.html)
- Open-source MTMC baseline: [regob/vehicle_mtmc](https://github.com/regob/vehicle_mtmc) (MIT license, YOLOv5 + DeepSORT or ByteTrack + hierarchical clustering)
- NVIDIA Metropolis MTMC: [Perception overview](https://docs.nvidia.com/mms/text/MDX_Perception_Overview.html), [MTMC KPI](https://docs.nvidia.com/mms/text/MDX_Multi_Camera_Tracking_KPI.html)
- DINOv3: [Hugging Face model card](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) (DINOv3 License, access approval required)

