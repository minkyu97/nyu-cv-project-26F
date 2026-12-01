# Detector selection and literature review — 2026-11-30

## Controlled CityFlow results

Seven pretrained detectors, 16 NMS configurations, same archived L40S predictions on 8,400 frames (S02: 4 × 600, S05: 6 × 1,000). For each detector, select NMS by the previous S02 IDF1. No S05-based tuning. Detector FPS is from the original L40S runs, before added external NMS and tracking; no fresh GPU timing is claimed.

| Detector | NMS | S02 IDF1 | S05 IDF1 | Recall IoU 0.30 | Recall IoU 0.50 | Recall IoU 0.75 | Small-box recall IoU 0.50 | Previous detector FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rtdetrv2-r50 | 0.40 | 99.25% | 97.96% | 99.79% | 90.88% | 10.78% | 44.61% | 41.1 |
| dfine-x | 0.40 | 99.49% | 97.30% | 99.86% | 91.42% | 13.21% | 52.33% | 44.3 |
| rfdetr-m | 0.40 | 99.08% | 97.13% | 99.77% | 90.18% | 10.94% | 49.11% | 20.2 |
| rfdetr-s | 0.40 | 99.19% | 97.10% | 99.76% | 89.52% | 11.21% | 40.10% | 20.0 |
| rfdetr-b | 0.60 | 99.06% | 96.71% | 99.76% | 90.13% | 11.86% | 47.50% | 20.1 |
| yolo26x | 0.40 | 99.15% | 96.56% | 99.41% | 90.90% | 12.60% | 46.54% | 126.0 |
| yolo26m | 0.40 | 99.17% | 95.84% | 98.70% | 90.61% | 11.85% | 47.99% | 144.5 |

Recall is computed by one-to-one maximum-cardinality matching on annotated boxes at confidence ≥ 0.25. The S05 denominator is 15,194 annotated frame/vehicle observations, including 621 with GT box area below 96² px (a local small-box definition, not COCO AP-small). Recall is observation-weighted; the existing IDF1 is camera-macro, GT-masked and evaluated at IoU 0.30. These are local diagnostic metrics, not full-scene official MTMC scores. CityFlow annotates only selected vehicles, so standard AP/precision cannot be recovered from these partial labels. [Official dataset description](https://www.aicitychallenge.org/2022-data-and-evaluation/).

| Finding | Evidence | Interpretation |
| --- | --- | --- |
| RT-DETRv2 leads identity continuity | S05 masked IDF1 97.96%; localization recall at 0.50 is 90.88% and at 0.75 is 10.78%. | The best detector-plus-tracker IDF1 does not imply the best frame-level localization. |
| D-FINE-X leads stricter localization in this subset | IoU 0.50 recall 91.42%; IoU 0.75 recall 13.21%; small-box IoU 0.50 recall 52.33%; normalized matched-center residual change 1.37% of GT diagonal. | Its strong box regression is consistent with these observations, but the model still experiences identity fragmentation. |
| YOLO26x is the throughput reference | After extra class-agnostic NMS 0.40, S05 IDF1 96.56% (from 94.61%); c020 reaches 100% IDF1 with no switches. | Same-vehicle car/truck duplicates explain a measurable part of the gap; the added NMS time has not been measured on GPU. |
| RF-DETR is costly in this adapter | S05 IDF1 competitive; original detector path around 20 FPS; CPU preprocessing ~15 ms/frame versus ~9 ms/frame for RT-DETRv2/D-FINE. | Profile native preprocessing and inference before attributing the throughput difference to architecture alone. |
| High-IoU results need annotation context | All seven selected configurations average predicted box area around 66–67% of GT area among IoU ≥ 0.50 matches. | Box extent conventions affect strict overlap. Review actual crops and avoid claiming 0.75 recall is the fraction of useful vehicle crops. |
| DEIMv2 conversion failed | Earlier Transformers variant yielded zero annotated vehicle recall even in FP32. | Do not generalize this to the authors’ native model. |

[November 19 same-frame failure analysis](analysis-20261119.md) · [Raw localization audit](localization-audit-20261130.json)

## Competition evidence

| Primary source | Detector lesson | Relevance |
| --- | --- | --- |
| [Liu et al., CVPRW 2021, City-Scale Multi-Camera Vehicle Tracking Guided by Crossroad Zones](https://openaccess.thecvf.com/content/CVPR2021W/AICity/html/Liu_City-Scale_Multi-Camera_Vehicle_Tracking_Guided_by_Crossroad_Zones_CVPRW_2021_paper.html) | First place in 2021 Track 3 (IDF1 80.95%); the solution used YOLOv5. | A straightforward detector can support a strong system. |
| [Specker et al., CVPRW 2022, Improving Multi-Target Multi-Camera Tracking by Track Refinement and Completion](https://openaccess.thecvf.com/content/CVPR2022W/AICity/html/Specker_Improving_Multi-Target_Multi-Camera_Tracking_by_Track_Refinement_and_Completion_CVPRW_2022_paper.html) | Fourth place in the same CityFlowV2 vehicle challenge. Used COCO-pretrained YOLOv5x6, confidence 0.10 and NMS; no detector fine-tune required in their setup. | Preserve detection coverage while reducing duplicate detections. Their downstream refinement is outside this detector experiment. |
| [Li et al., CVPRW 2022, Multi-Camera Vehicle Tracking System](https://openaccess.thecvf.com/content/CVPR2022W/AICity/html/Li_Multi-Camera_Vehicle_Tracking_System_for_AI_City_Challenge_2022_CVPRW_2022_paper.html) | Second place (official IDF1 84.37%); pipeline emphasized augmentation, multi-level association and tracklet merging. | Detector rankings alone cannot explain overall challenge scores. |

Competition scores refer to whole MTMC systems, not our local GT-masked single-camera IDF1; do not compare the percentages directly. Later AI City tracks may target people or other tasks.

## Prioritized candidate experiments (planning snapshot)

The status column describes the plan before execution. See the [completed 10-model benchmark](candidate-benchmark-20261130.md) for the subsequent results, including the author-native DEIMv2 checkpoint.

| Priority | Candidate | Design and evidence | Controlled question | Status / checkpoint |
| --- | --- | --- | --- | --- |
| 1 | YOLO26x, one-to-one head | Same weights support an NMS-free output head. [Ultralytics docs](https://docs.ultralytics.com/guides/end2end-detection). | Does reducing duplicate predictions in the model itself preserve recall and improve IDF1 relative to the selected default-head + NMS 0.40? | Untested; use existing checkpoint with `nms=False` on the installed version. |
| 2 | RT-DETRv2-R18 | 20.2M parameter HF checkpoint. Authors report v2-S COCO AP 48.1 versus v2-L 53.4; T4 TensorRT FP16 217 versus 108 FPS. [Authors’ table](https://github.com/lyuwenyu/RT-DETR). | How much identity quality can be retained with a smaller backbone? | Untested; [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd). |
| 3 | RT-DETRv4-M | Learns from a frozen DINOv3 teacher during training; teacher removed for inference. COCO AP 53.7 and T4 TensorRT FP16 5.91 ms reported in ECCV 2026 paper/repository. | Does stronger pretrained representation yield a better speed/coverage tradeoff? | Untested; [paper](https://arxiv.org/abs/2510.25257v2), [official weights/config](https://github.com/AIMIA-PKU/RT-DETRv4). |
| 4 | ECDet-S / M | The TMLR 2026 EdgeCrafter uses task-specific distillation with compact ViTs. COCO-only S/M AP 51.7/54.3; T4 TensorRT FP16 batch-1 latency 5.41/7.98 ms. | Can compact vision features retain small-vehicle coverage with lower latency? | Untested; [paper](https://arxiv.org/abs/2603.18739v5), [S](https://huggingface.co/Intellindust/ECDet_S), [M](https://huggingface.co/Intellindust/ECDet_M), [official code](https://github.com/Intellindust-AI-Lab/EdgeCrafter). |
| 5 | DEIMv2-S, native | Spatial Tuning Adapter forms multi-resolution features from a compact DINOv3 backbone. Authors report 50.9 COCO AP with ~9.7M parameters. | Does the original model resolve the earlier zero-recall adapter failure? | Untested native runtime; [paper](https://arxiv.org/abs/2509.20787v5), [official HF checkpoint](https://huggingface.co/Intellindust/DEIMv2_DINOv3_S_COCO). |
| 6 | D-FINE-M, Objects365-to-COCO | Same bounding-box distribution-refinement family and pretraining pathway as current D-FINE-X. [Paper](https://arxiv.org/abs/2410.13842). | Does the smaller model retain the current advantage in small-box and stricter IoU recall? | Untested; [HF checkpoint](https://huggingface.co/ustc-community/dfine-medium-obj2coco). |

Published COCO AP/latency numbers motivate candidates only. They are not estimates of CityFlow IDF1, L40S PyTorch pipeline FPS, or comparative rankings across different execution setups.

## Evaluation protocol

- Verify native checkpoints and output class mapping in FP32 before batching; pin weights and code versions.
- Hold camera clips, tracker configuration, runtime hardware, precision, and timing boundaries fixed. Compare native and class-agnostic NMS; select on S02.
- Report one-to-one GT coverage at IoU 0.30/0.50/0.75, small-box coverage, identity switches, fragmentation, and masked IDF1. Time decode, preprocessing, forward, NMS and tracking separately.
- Inspect same-frame missed boxes, duplicates and genuinely different nearby vehicles; distinguish GT-mask artifacts from actual accuracy improvements.
- For a domain-adaptation experiment, use a traffic dataset with complete vehicle annotations (e.g. [UA-DETRAC](https://arxiv.org/abs/1511.04136)) rather than treating every unlabeled CityFlow vehicle as background. Use a fresh evaluation split for formal conclusions after exploratory S05 inspection.

## Reproduce the new audit

```bash
cd experiments/detector_comparison
uv sync --locked
uv run --locked python localization_audit.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" "$CACHE_B" --out results/localization-audit-20261130.json
```

All 70 detector/camera cache SHA-256 hashes match the November 19 replay inputs. The audit completes all 16 configurations. At the time of this planning snapshot, NYU Torch SSH was unavailable. All seven candidates were subsequently benchmarked on L40S: see the [completed full benchmark](candidate-benchmark-20261130.md).

Recommended current finalists: RT-DETRv2-R50 for identity quality, D-FINE-X for localization, and YOLO26x for throughput. Examine whether new candidates improve this trade-off under the fixed protocol.
