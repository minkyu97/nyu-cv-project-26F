# Archived comparison snapshot

Superseded by the [authoritative results](../../README.md#3-detector-results). Retained for provenance only.

## Detector: controlled full benchmark

8,400 frames, L40S FP16, fixed BoT-SORT. External NMS is selected on S02; S05 is the comparison split. Recall is one-to-one GT coverage at IoU 0.50 (confidence ≥ 0.25). Warm FPS excludes external NMS and tracking.

| Detector | NMS IoU | S05 IDF1 | S05 Recall @ IoU 0.50 | Small-box recall @ IoU 0.50 | Warm FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| RT-DETRv2-R50 | 0.40 | 97.96% | 90.88% | 44.61% | 40.0 |
| D-FINE-X | 0.40 | 97.30% | 91.42% | 52.33% | 40.6 |
| RT-DETRv4-M | 0.40 | 97.00% | 91.11% | 47.02% | 43.1 |
| ECDet-S | 0.60 | 96.67% | 90.66% | 50.24% | 40.3 |
| YOLO26x | 0.40 | 96.56% | 90.90% | 46.54% | 122.8 |
| D-FINE-M | 0.40 | 96.45% | 91.35% | 51.69% | 38.0 |
| YOLO26x One-to-One | 0.40 | 96.27% | 90.42% | 44.12% | 84.0 |
| ECDet-M | 0.40 | 95.87% | 90.18% | 45.73% | 33.0 |
| DEIMv2-S (native) | 0.40 | 95.76% | 94.98% | 74.07% | 42.4 |
| RT-DETRv2-R18 | 0.40 | 95.00% | 91.17% | 40.58% | 43.5 |

[Full benchmark and analysis](../benchmark/details.md) · [Archived RF-DETR and YOLO26m comparisons with independently selected NMS](../diagnostics/literature-review.md)

## Tracker: fixed archived detections

| Tracker (archived YOLO26x MPS FP16 boxes) | S05 IDF1 | CPU ms/frame | S05 Same-ID Recovery (5 Frames) | S05 Same-ID Recovery (15 Frames) | S05 Same-ID Recovery (30 Frames) | S05 Same-ID Recovery (45 Frames) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BoT-SORT (buffer 30) | **94.58%** | **0.89** | **66/66 (100.0%)** | **59/66 (89.4%)** | **35/66 (53.0%)** | 0/66 (0.0%) |
| BoT-SORT (buffer 60) | 94.57% | 0.91 | **66/66 (100.0%)** | **59/66 (89.4%)** | **35/66 (53.0%)** | **15/66 (22.7%)** |
| TrackTrack | 93.81% | 1.06 | 63/66 (95.5%) | 48/66 (72.7%) | 12/66 (18.2%) | 0/66 (0.0%) |
| BoostTrack++ | 89.53% | 1.40 | 60/64 (93.8%) | 48/64 (75.0%) | 26/64 (40.6%) | 0/64 (0.0%) |

BoostTrack++ requires three hits before emitting a recovered track. Recovery is checked within three frames after the gap, so its reported recovery rates are window-dependent lower bounds.
