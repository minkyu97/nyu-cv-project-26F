# Detector comparison

Evaluate pretrained vehicle detectors for the CityFlowV2 pipeline while keeping the tracker fixed. The objective is to find a useful accuracy–throughput trade-off, not to compare whole cross-camera Re-ID systems.

## 1. Summary

| Question | Finding |
| --- | --- |
| Which detector gives the highest tracking accuracy? | **RT-DETRv2-R50**, 97.96% S05 IDF1. |
| Which gives the most throughput among these ten configurations? | **YOLO26x**, 122.8 FPS with 96.56% IDF1. |
| Which localizes small vehicles best? | **DEIMv2-S (native)**, 74.07% small-box recall at IoU 0.50. Its IDF1 is only 95.76%. |
| Does a newer or smaller model necessarily improve the result? | No. None of the seven additional configurations exceeds R50 in IDF1, and none exceeds YOLO26x in measured throughput among these ten configurations. |

**Recommendation:** keep RT-DETRv2-R50 for priority on identity accuracy and YOLO26x for priority on throughput. D-FINE-X is a balanced alternative; DEIMv2-S is promising for tighter/smaller boxes, but association remains a bottleneck.

## 2. Setup

| Item | Value |
| --- | --- |
| Dataset | CityFlowV2 validation, fixed 8,400-frame subset |
| S02 (NMS selection) | `c006`, `c007`, `c008`, `c009`: frames 1–600 each |
| S05 (comparison) | `c010`, `c016`, `c020`, `c025`, `c029`, `c033`: frames 1–1,000 each |
| Hardware | NYU Torch NVIDIA L40S; FP16; batch size 8 |
| Input | Pretrained COCO detectors, 640-pixel input, vehicle classes car/bus/truck, no CityFlow training |
| Tracker | Fixed BoT-SORT, box-only replay, reset per camera |
| Post-processing | Test no extra NMS, class-agnostic NMS at IoU 0.40 and 0.60 on identical cached boxes. Select by S02 camera-macro IDF1. |
| IDF1 | GT-masked single-camera IDF1 at IoU 0.30, macro-averaged over cameras |
| Recall | One-to-one GT coverage at specified IoU, confidence ≥ 0.25, weighted by GT observations; small box means GT area < 96² pixels |
| FPS | Warm detector path: video decode, preprocessing, inference and native post-processing. Excludes first four batches per camera, external NMS and tracking. |
| Environment | Python 3.12, locked `uv` project; optional pinned native-model overlay. [Reproduction instructions](REPRODUCE.md) |

CityFlow's annotations cover selected vehicles, not every object. These are diagnostic single-camera scores, not official MTMC scores or COCO AP. S05 was inspected in earlier exploratory work; it is not a pristine test set. FPS includes shared-cluster decoding and preprocessing, so small speed differences do not establish architecture-only latency differences.

## 3. Detector results

Ten configurations, same frame subset and fixed tracker. Additional NMS is selected on S02, not S05. Recall columns refer to S05 and IoU 0.50. The 621 small-box observations are not 621 distinct vehicles.

<!-- BENCHMARK TABLE START -->
| Detector | NMS IoU | S02 IDF1 (selection) | S05 IDF1 | Recall @ IoU 0.50 | Small-box recall | Warm FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RT-DETRv2-R50 | 0.40 | 99.25% | 97.96% | 90.88% | 44.61% | 40.0 |
| D-FINE-X | 0.40 | 99.49% | 97.30% | 91.42% | 52.33% | 40.6 |
| RT-DETRv4-M | 0.40 | 98.97% | 97.00% | 91.11% | 47.02% | 43.1 |
| ECDet-S | 0.60 | 98.91% | 96.67% | 90.66% | 50.24% | 40.3 |
| YOLO26x | 0.40 | 99.15% | 96.56% | 90.90% | 46.54% | 122.8 |
| D-FINE-M | 0.40 | 95.48% | 96.45% | 91.35% | 51.69% | 38.0 |
| YOLO26x One-to-One | 0.40 | 98.92% | 96.27% | 90.42% | 44.12% | 84.0 |
| ECDet-M | 0.40 | 99.10% | 95.87% | 90.18% | 45.73% | 33.0 |
| DEIMv2-S (native) | 0.40 | 99.29% | 95.76% | 94.98% | 74.07% | 42.4 |
| RT-DETRv2-R18 | 0.40 | 97.91% | 95.00% | 91.17% | 40.58% | 43.5 |
<!-- BENCHMARK TABLE END -->

![Accuracy versus speed and small-box recall](results/figures/accuracy-speed.png)

[Detailed camera-level metrics, NMS ablation, short screening and verification](results/benchmark/details.md) · [Archived RF-DETR and YOLO26m controlled comparison](results/diagnostics/literature-review.md#controlled-cityflow-results)

## 4. Error analysis

| Finding | Direct evidence |
| --- | --- |
| Better localization does not guarantee better tracking. | DEIMv2-S detects 252/253 annotated observations of one c029 vehicle but assigns two track IDs. YOLO26x detects 250/253 and keeps one ID. |
| Smaller models can lose identity quality even with strong coverage. | R18 in c020 assigns one track ID to two different GT vehicles; the R50 uses separate IDs. |
| A newer model can still produce extra association errors. | RT-DETRv4-M has zero detection misses at IoU 0.30 in c033, but 12 ID switches versus R50's 9. |
| NMS-free inference can still produce overlapping class predictions. | YOLO26x One-to-One emits identical car/truck boxes for the same vehicle in c020; external NMS improves the S05 score. |

![Same vehicle, different identities](results/figures/c029-identity.png)

[Identity replay evidence](results/diagnostics/identity/) · [Earlier controlled NMS and runtime analysis](results/diagnostics/prior-analysis/report.md) · [Model and competition literature](results/diagnostics/literature-review.md)

## 5. Tracker recovery (secondary experiment)

Fixed archived YOLO26x MPS FP16 boxes, independent of the detector benchmark above. Compare clean IDF1 and same-ID recovery after simulated detection gaps; denominators count eligible GT vehicles with a matched track before the gap.

| Tracker | S05 IDF1 | CPU ms/frame | 5 frames | 15 frames | 30 frames | 45 frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BoT-SORT (buffer 30) | 94.58% | 0.89 | 66/66 | 59/66 | 35/66 | 0/66 |
| BoT-SORT (buffer 60) | 94.57% | 0.91 | 66/66 | 59/66 | 35/66 | 15/66 |
| TrackTrack | 93.81% | 1.06 | 63/66 | 48/66 | 12/66 | 0/66 |
| BoostTrack++ | 89.53% | 1.40 | 60/64 | 48/64 | 26/64 | 0/64 |

The three-frame recovery window affects BoostTrack++ because it requires three hits before emitting a track; these recovery rates are window-dependent lower bounds. No appearance embeddings or camera motion compensation are supplied. [Raw tracker results](results/tracker/gap-recovery.json).

## 6. Code and reproduction

| File | Purpose |
| --- | --- |
| `benchmark.py` | Primary detector experiment: inference, cache/replay, timing and S02 NMS selection. |
| `detector_models.py` | Pinned checkpoint adapters for the detector families and their common output format. |
| `detect.py`, `evaluate.py` | Shared detection, NMS, tracking and evaluation helpers. |
| `analyze_errors.py`, `localization_audit.py`, `probe_runtime.py` | Diagnostics and controlled error analysis. |
| `summarize_results.py` | Rebuild or verify the single comparison table from measured JSON. |
| `tracker_robustness.py`, `log_wandb.py` | Secondary tracker replay and experiment logging. |
| `reproduce.py`, `run.sh`, `torch_shortlist.sbatch` | Historical reference reproduction utilities; not the primary ranking. |

[Run instructions](REPRODUCE.md) · [Results and evidence index](results/README.md) · [W&B](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f) (10 full CUDA and 10 local MPS screening runs).
