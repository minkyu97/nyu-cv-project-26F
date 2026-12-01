# Benchmark diagnostics and verification

All candidates use pretrained checkpoints (no CityFlow training), fixed BoT-SORT and the same GT-masked single-camera metric. Each NMS choice maximizes S02 camera-macro IDF1; S05 is not used to choose thresholds. This is an exploratory comparison on a previously inspected validation subset, not official MTMC performance.

## Full 8,400-frame benchmark

See the [final comparison table](../../README.md#3-detector-results). All 10 configurations completed on L40S FP16 at batch size eight.

### S05 camera-level IDF1

| Detector | c010 | c016 | c020 | c025 | c029 | c033 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26x | 99.75% | 99.26% | 100.00% | 99.79% | 84.93% | 95.62% |
| rtdetrv2-r50 | 99.26% | 99.73% | 99.71% | 99.42% | 93.43% | 96.22% |
| dfine-x | 99.35% | 99.70% | 100.00% | 99.71% | 89.20% | 95.83% |
| yolo26x-o2o | 99.65% | 99.36% | 99.56% | 99.58% | 83.82% | 95.67% |
| rtdetrv2-r18 | 99.45% | 99.16% | 93.79% | 95.86% | 85.94% | 95.80% |
| dfine-m | 99.31% | 99.63% | 99.93% | 99.34% | 89.43% | 91.06% |
| deimv2-native-s | 99.35% | 99.71% | 99.93% | 99.63% | 80.64% | 95.29% |
| ecdet-s | 99.55% | 99.24% | 99.78% | 99.09% | 86.44% | 95.89% |
| ecdet-m | 99.65% | 99.76% | 94.15% | 99.92% | 90.58% | 91.16% |
| rtdetrv4-m | 99.80% | 99.70% | 99.93% | 98.63% | 91.05% | 92.88% |

### S05 errors and full-subset timing breakdown

| Detector | ID switches | Misses | GT-masked FP | Full-subset decode ms/frame | Full-subset detector ms/frame | Center jitter | Box/GT area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26x | 18 | 77 | 523 | 5.11 | 3.04 | 1.43% | 66.58% |
| rtdetrv2-r50 | 19 | 31 | 533 | 5.73 | 19.30 | 1.46% | 66.02% |
| dfine-x | 16 | 22 | 580 | 5.21 | 19.40 | 1.37% | 66.81% |
| yolo26x-o2o | 20 | 94 | 504 | 8.25 | 3.66 | 1.42% | 66.48% |
| rtdetrv2-r18 | 23 | 50 | 525 | 5.66 | 17.34 | 1.49% | 66.37% |
| dfine-m | 20 | 32 | 602 | 6.15 | 20.16 | 1.39% | 66.73% |
| deimv2-native-s | 23 | 22 | 437 | 5.40 | 18.21 | 1.55% | 67.87% |
| ecdet-s | 18 | 37 | 569 | 5.70 | 19.12 | 1.43% | 66.49% |
| ecdet-m | 18 | 30 | 477 | 6.66 | 23.61 | 1.42% | 66.29% |
| rtdetrv4-m | 22 | 41 | 525 | 5.17 | 18.03 | 1.40% | 66.38% |

### NMS ablation (same cached boxes)

| Detector | S05 no external NMS | S05 NMS 0.40 | S05 NMS 0.60 | S02-selected NMS |
| --- | ---: | ---: | ---: | ---: |
| yolo26x | 94.61% | 96.56% | 97.28% | 0.4 |
| rtdetrv2-r50 | 71.66% | 97.96% | 96.55% | 0.4 |
| dfine-x | 67.16% | 97.30% | 96.89% | 0.4 |
| yolo26x-o2o | 90.09% | 96.27% | 97.06% | 0.4 |
| rtdetrv2-r18 | 62.43% | 95.00% | 94.58% | 0.4 |
| dfine-m | 68.88% | 96.45% | 95.37% | 0.4 |
| deimv2-native-s | 71.64% | 95.76% | 95.56% | 0.4 |
| ecdet-s | 76.00% | 96.79% | 96.67% | 0.6 |
| ecdet-m | 77.75% | 95.87% | 97.31% | 0.4 |
| rtdetrv4-m | 73.97% | 97.00% | 96.34% | 0.4 |

## 400-frame screening (Apple M1 Pro MPS, FP16, batch 8)

Four continuous 100-frame windows: S02/c008 501–600, S02/c009 1–100, S05/c020 801–900, S05/c029 601–700. High IDF1 on short windows does not establish long-duration identity continuity. MPS fallback and system load may affect timing.

10/10 completed models.

| Detector | NMS | S02 IDF1 | S05 IDF1 | S05 R@0.30 | S05 R@0.50 | S05 R@0.75 | S05 small R@0.50 | Warm FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yolo26x | 0.4 | 99.59% | 100.00% | 100.00% | 95.75% | 16.00% | 100.00% | 14.4 |
| rtdetrv2-r50 | 0.4 | 99.67% | 100.00% | 100.00% | 95.25% | 13.50% | 100.00% | 7.6 |
| dfine-x | 0.4 | 99.71% | 99.83% | 100.00% | 98.00% | 22.75% | 100.00% | 5.8 |
| yolo26x-o2o | 0.4 | 99.63% | 100.00% | 100.00% | 95.75% | 15.00% | 100.00% | 18.0 |
| rtdetrv2-r18 | 0.4 | 94.19% | 99.15% | 100.00% | 94.75% | 11.25% | 100.00% | 13.1 |
| dfine-m | 0.4 | 99.63% | 100.00% | 100.00% | 95.75% | 18.25% | 100.00% | 10.8 |
| deimv2-native-s | 0.4 | 99.84% | 99.15% | 100.00% | 99.75% | 28.25% | 100.00% | 7.7 |
| ecdet-s | 0.4 | 99.67% | 99.77% | 100.00% | 99.25% | 15.25% | 100.00% | 8.0 |
| ecdet-m | 0.4 | 99.59% | 100.00% | 100.00% | 97.00% | 15.50% | 100.00% | 8.1 |
| rtdetrv4-m | 0.4 | 98.55% | 100.00% | 100.00% | 96.50% | 12.00% | 100.00% | 12.1 |

## Verified failure cases

### Why stronger box recall does not always increase IDF1

| Case | Observed evidence | Interpretation |
| --- | ---: | ---: |
| DEIMv2-S, S05/c029, GT 512 | 252/253 detection hits at IoU ≥ 0.30; track ID 1128 for 106 observations, 1379 for 146, one unmatched. YOLO26x: 250/253 detection hits but all 253 under ID 432. | DEIMv2 has better detection coverage but the tracker fragments the same vehicle across the unannotated interval. |
| RT-DETRv2-R18, S05/c020 | All 690 GT observations have detector coverage, no track misses and no reported ID switches; track ID 52 is assigned to GT 330 (41 observations) and GT 343 (46). R50 uses separate IDs. | A tracker can merge distinct identities without recording a per-GT ID switch. IDF1 penalizes that global assignment. |
| ECDet-M, S05/c020 | No track misses; track ID 772 is assigned to GT 336 (36 observations) and GT 422 (89). ECDet-S and RT-DETRv4-M keep separate best-overlap IDs. | Larger ECDet does not guarantee better tracking; this is an identity merge. NMS 0.60 raises S05 IDF1 to 97.31%, but S02 selected 0.40. |
| RT-DETRv4-M, S05/c033 | Zero detection misses at IoU 0.30, 12 ID switches versus R50’s 9; track ID 116 is assigned to GT 498 (218 observations) and GT 572 (159). R50 has no such substantial shared-ID case. | Accurate coverage cannot prevent two temporally distinct vehicles from sharing one track. |
| D-FINE-M, S02/c008, GT 124 | All 471 GT observations matched; best-overlap IDs 138 (200) and 532 (271). R50 uses ID 13 for all 471. | Identity fragmentation, not a complete failure to detect the vehicle. |
| YOLO26x one-to-one head, S05/c020 screening | Frame 804: GT 422 overlaps car (0.698) and truck (0.264) predictions with pair IoU 1.00. Extra GT-overlapping candidates: 61 → 0 with NMS 0.40. | NMS-free output can still contain duplicate same-object class hypotheses. |

[Same-frame comparison](../figures/c029-identity.png) · [GT identity replay](../diagnostics/identity/c029.json) · [Other identity failures](../diagnostics/identity/failure-cases.json) · [c033 identity replay](../diagnostics/identity/c033.json)

## Interpretation notes

- Recall is one-to-one GT coverage at confidence ≥ 0.25 and the indicated IoU. Small means GT area < 96² px. CityFlow labels only selected vehicles, so standard detector AP and global precision are not available. IDF1 uses GT-overlap masking at IoU 0.30; extra GT-overlapping tracks may include real unannotated vehicles.

- Warm FPS includes video decoding, preprocessing, inference and native post-processing, after discarding four batches per camera. External NMS and tracking are separately timed in the raw JSON. The GPU jobs used different L40S devices and overlapping CPU/storage resources; the detector-path and decode columns help separate latency sources, rather than treating total FPS as architecture-only speed.

- Each model used explicit pinned weights and official implementations for the native candidates. The RT-DETRv4 adapter registers existing CPU positional embeddings as non-persistent buffers before transferring to GPU; checkpoint parameters are loaded strictly. DEIMv2 and EdgeCrafter restore only omitted shared safetensor aliases and then load strictly.

[Literature and prior baselines](../diagnostics/literature-review.md) · [Reproduction instructions](../../REPRODUCE.md) · [Exact duplicate example](../diagnostics/identity/duplicate-example.json) · [Per-model JSON](runs) · [Run provenance](provenance.json) · [Accuracy/speed chart](../figures/accuracy-speed.png)

## Verification

| Check | Result |
| --- | --- |
| NYU Torch scheduler (10 tasks) | All completed, exit code 0:0 |
| Local/HPC source inputs | All 10 videos and 10 GT files have matching SHA-256 |
| Screen/full detection caches | All 140 array SHA-256 hashes verified |
| DEIMv2-S local replay | Full 8,400-frame IDF1 and recall match both scenes and all three NMS configurations |
| Code | Python compilation, lint, shell syntax and diff checks passed |
| W&B | 10 screen + 10 full runs verified finished with S05 IDF1 |

[W&B project](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f) — filter by `detector-candidates-full-cuda-20261130` or `detector-candidates-screen-mps-20261130`.

### Cleanup verification (December 1)

| Check | Result |
| --- | --- |
| Result organization | All 57 original JSON and figure files have identical SHA-256 checksums after relocation. |
| Summary generator | All 20 raw reports regenerate exactly the original numeric summary and current README table. |
| Cached replay | All ten 400-frame screen runs and the full 8,400-frame DEIMv2-S run reproduce selected NMS, every camera metric, split metric and box-cache hash exactly. |
| Fresh detector-positive controls | All ten configurations pass 16-frame MPS FP16 smoke checks. |
| Reproduction | uv lock check, Python compilation, undefined-name/syntax lint checks, internal links, shell syntax and ten-task scheduler argument dry-run pass. |
| Independent review | No blocking issues after cleanup; CUDA synchronization and throughput scope clarifications incorporated. |

The full L40S results above are the original measured runs; the cleanup validation does not claim new GPU timings.
