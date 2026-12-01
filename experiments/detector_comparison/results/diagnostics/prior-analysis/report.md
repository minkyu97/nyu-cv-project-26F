# Additional detector tests

## Identical-box NMS ablation

8,400 frames across the original ten S02/S05 cameras. Replay the archived L40S detections with BoT-SORT fixed. Select settings on S02. S05 columns show the transfer outcome. Scores use the project's GT-masked, camera-macro IDF1 evaluator; they are not official full-video CityFlow MTMC scores.

| Detector | Before | S02 IDF1 before | S02 IDF1 at NMS 0.40 | S05 IDF1 before | S05 IDF1 at NMS 0.40 | S05 change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26x | Native class-aware NMS | 98.36% | 99.15% | 94.61% | 96.56% | +1.95 pp |
| YOLO26m | Native class-aware NMS | 97.80% | 99.17% | 93.76% | 95.84% | +2.08 pp |
| RT-DETRv2-R50 | External NMS 0.60 | 97.05% | 99.25% | 96.55% | 97.96% | +1.41 pp |
| D-FINE-X | External NMS 0.60 | 99.10% | 99.49% | 96.89% | 97.30% | +0.41 pp |
| RF-DETR-S | External NMS 0.60 | 98.91% | 99.19% | 97.12% | 97.10% | -0.02 pp |
| RF-DETR-M | External NMS 0.60 | 98.98% | 99.08% | 97.40% | 97.13% | -0.27 pp |
| RF-DETR-B | External NMS 0.60 | 99.06% | 98.92% | 96.71% | 97.16% | +0.45 pp |

YOLO26x with NMS 0.60 reached 97.28% S05 IDF1. S02 selected NMS 0.40 over 0.60, which reached 96.56% on S05. The 97.28% result is an exploratory S05 outcome.

[All detector replays](error-analysis.json) / [YOLO NMS replays](yolo-nms-analysis.json)

## Why the scores differ

| Case | Direct observation | Explanation supported by the test |
| --- | --- | --- |
| YOLO26x, c020 | Recall 100%, IDF1 94.86%, 3 ID switches. GT observations with both car and truck boxes numbered 51. Adding class-agnostic NMS reached 100% IDF1 with zero switches. | Class-aware suppression keeps overlapping boxes assigned different classes. BoT-SORT can create two tracks for one vehicle. |
| RT-DETRv2, c008 | NMS 0.60 to 0.40 raised masked IDF1 from 91.27% to 99.57%. At frame 580, an unannotated rear vehicle overlaps the foreground vehicle's GT. | The mask can count a real nearby vehicle as FP. Suppressing its box can improve the score while removing a useful detection. |
| RT-DETRv2, c008 metric sensitivity | At matching/masking IoU 0.30, the NMS gain was 8.30 pp. At IoU 0.50 it was 0.22 pp, with zero masked FP for both variants. | A large part of the reported c008 gain depends on the GT-overlap rule. |
| RF-DETR-B, c029 | At frame 642, IDs 842 and 1090 cover the same partly occluded vehicle with box IoU 0.546. NMS 0.60 splits GT 512's 253 annotated observations into 106 and 147. NMS 0.40 keeps all 253 under one ID. | Full-height and visible-part boxes can survive NMS 0.60 together and create competing tracks. Stronger suppression fixed this example. |
| D-FINE-X, c029 | Recall 99.34% and IDF1 87.39%. GT 515 split into 86 and 71 observations under separate IDs. RT-DETRv2 kept 156 observations under one ID. | Strong detection recall does not guarantee stable association. |
| YOLO26m versus YOLO26x | c025 recall was 96.18% versus 99.00%. c020 IDF1 was 98.85% versus 94.86%. | Model size changes coverage and class ambiguity differently across cameras. Larger models can still lose on an individual camera. |
| RF-DETR S/M/B | At NMS 0.60, S05 IDF1 was 97.12%, 97.40% and 96.71%. NMS 0.40 helped B and slightly reduced S/M. | Each checkpoint's box geometry and association behavior respond differently to suppression. |

[Same-frame comparison](../../figures/prior-same-frame-comparison.png) / [Occlusion and ID comparison](../../figures/prior-c029-occlusion.png) / [Matching-IoU sensitivity](iou-sensitivity.json) / [Identity segments](identity-breaks.json)

GT 512 has no annotation during frames 616–688. The frame-642 same-vehicle interpretation uses visual continuity through the occlusion; the 253-observation identity counts use annotated frames. The RF-DETR-B track changes during the occlusion while detections continue. RT-DETRv2 maintains one ID in this example.

## Longer-buffer counterfactual

Same c029 detections, same NMS, BoT-SORT buffer 30 versus 60. All four configurations retain exactly the same IDF1, switch, miss and masked-FP counts.

| Detector | NMS | c029 IDF1, buffer 30 | c029 IDF1, buffer 60 |
| --- | ---: | ---: | ---: |
| RF-DETR-B | 0.60 | 86.80% | 86.80% |
| RF-DETR-B | 0.40 | 90.35% | 90.35% |
| D-FINE-X | 0.60 | 87.39% | 87.39% |
| D-FINE-X | 0.40 | 89.20% | 89.20% |

A longer lost-track buffer did not repair these association errors. D-FINE's GT 515 is tracked under intermediate ID 2407 during part of its unannotated occlusion, before later using ID 2608. A new track can take over while boxes are still available.

[Buffer test](buffer-analysis.json)

## CPU preprocessing

Intel Xeon Platinum 8592+, batch 8, one Torch thread. Timings cover the processor with decoded RGB frames. Forward inference and video decoding are additional stages.

| Model | CPU preprocessing ms/frame | Model input |
| --- | ---: | --- |
| RF-DETR-S | 15.52 | 512 x 512 |
| RF-DETR-M | 15.26 | 576 x 576 |
| RT-DETRv2-R50 | 8.88 | 640 x 640 |
| D-FINE-X | 8.91 | 640 x 640 |

The measured preprocessing cost contributes to the RF-DETR runtime in this Transformers adapter. Complete GPU-stage timing remains unmeasured in this follow-up: the new GPU probe was cancelled while queued. No new optimized detector FPS is claimed here.

[Preprocessing measurements](preprocessor-probes.json)

## DEIMv2 checkpoint probe

| Test | Observation |
| --- | --- |
| FP16 full subset and FP32 100-frame smoke | Zero vehicle recall in the tested Transformers port. |
| Four FP32 configurations on c020 frame 872 | Switching normalization and backbone output stages still produced no vehicle above confidence 0.25. Some variants classified image regions as indoor objects. |
| Checkpoint load | Zero missing keys and zero unexpected keys. Loading all weights does not verify conversion correctness. |

The port/configuration remains suspect. These tests do not establish DEIMv2's native vehicle-detection performance.

[DEIMv2 configuration probe](deim-config-probe.json)

## Tracker confirmation probe

| BoostTrack++ setting | First output after detections resume at frame 145 | ID before gap | ID after gap |
| --- | ---: | ---: | ---: |
| min_hits 3 | Frame 148 | 1 | 2 |
| min_hits 1 | Frame 146 | 1 | 2 |

A controlled 45-frame dropout shows that the three-frame recovery window can mark a newly confirmed BoostTrack++ track as missing. Lowering min_hits emits it sooner but still gives it a new ID.

[Controlled confirmation probe](boosttrack-confirmation.json)

## Architecture context

| Model | Published design | What the current tests establish |
| --- | --- | --- |
| YOLO26 | One-to-many and one-to-one prediction heads with configurable NMS. | Class-aware duplicate car/truck outputs explain a measurable part of our YOLO tracking error. |
| RT-DETRv2 | Selective multi-scale feature sampling and improved training. | It maintained a partial-vehicle track through one occlusion; the RF-DETR NMS counterfactual shows that inference settings also account for that example. |
| D-FINE | Iterative refinement of bounding-box distributions. | High recall in this setup coexists with identity fragmentation. |
| RF-DETR | DINOv2 features and architecture search over accuracy/latency. | Checkpoint differences and CPU preprocessing both matter in our current adapter. |

Architecture describes the design. Our controlled replays identify effects of the inference and scoring settings on these clips.

[YOLO26 documentation](https://docs.ultralytics.com/guides/end2end-detection) / [RT-DETRv2 paper](https://arxiv.org/abs/2407.17140) / [D-FINE paper](https://arxiv.org/abs/2410.13842) / [RF-DETR paper](https://arxiv.org/abs/2511.09554)

## Reproduce

```bash
cd experiments/detector_comparison
uv sync --locked

# Set CITYFLOW_DATASET to the extracted AICity22_Track1_MTMC_Tracking directory.
# CACHE_A and CACHE_B are runner cache roots, each containing detections/.
# Use the two archived caches, or generate all required boxes in one cache:
uv run --locked python reproduce.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" --out cache/source-analysis \
  --models yolo26x yolo26m rtdetrv2-r50 dfine-x rfdetr-s rfdetr-m rfdetr-b \
  --device cuda --dtype float16 --batch-size 8
# For a newly generated single cache, set CACHE_B to a separate empty directory.

uv run --locked python analyze_errors.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" "$CACHE_B" \
  --models yolo26x yolo26m rtdetrv2-r50 dfine-x rfdetr-s rfdetr-m rfdetr-b \
  --nms 0.4 0.6 --out cache/error-analysis.json --tracks "$TRACK_OUTPUT"
uv run --locked python analyze_errors.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" --models yolo26x yolo26m --nms-yolo --nms 0.4 0.6 \
  --out cache/yolo-nms-analysis.json --tracks "$TRACK_OUTPUT"
uv run --locked python analyze_errors.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" "$CACHE_B" --models rtdetrv2-r50 --nms 0.4 0.6 \
  --camera S02/c008 --match-iou 0.5 \
  --out cache/iou-sensitivity.json --tracks "$TRACK_OUTPUT"
uv run --locked python analyze_errors.py --dataset "$CITYFLOW_DATASET" \
  --cache "$CACHE_A" "$CACHE_B" --models rfdetr-b dfine-x --nms 0.4 0.6 \
  --camera S05/c029 --track-buffer 60 \
  --out cache/buffer-analysis.json --tracks "$TRACK_OUTPUT"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python probe_runtime.py --preprocessor-only \
  --dataset "$CITYFLOW_DATASET" --out "$PROBE_OUTPUT"
uv run --locked python probe_runtime.py --deim-only --deim-device cpu \
  --dataset "$CITYFLOW_DATASET" --camera S05/c020 --frames 872 --out "$PROBE_OUTPUT"
# Prepare the pinned, patched BoostTrack checkout as described in REPRODUCE.md.
uv run --locked python probe_runtime.py \
  --tracker-confirmation-dir "$BOOSTTRACK_DIR" --out "$PROBE_OUTPUT"
```

Caches use the existing runner layout under detections/profile/model/scene. The JSON records input file hashes. Use distinct TRACK_OUTPUT directories for different evaluator thresholds if retaining their .npy files. Preparation of the dataset and pinned BoostTrack checkout is in the [reproduction instructions](../../../REPRODUCE.md).

| Verification | Outcome |
| --- | --- |
| Original detector baseline replay | All 70 camera scores from seven archived GPU detector runs match exactly. |
| Expanded error metrics | Default-IoU IDF1 is asserted equal to the existing evaluator for every replay. |
| NMS tests | 16 configurations across the same 8,400 frames. |
| Evaluator sensitivity | Two additional 600-frame c008 replays at IoU 0.50. |
| Buffer sensitivity | Four additional 1,000-frame c029 replays at buffer 60. |
| Other probes | Four DEIM configurations, four CPU preprocessors, two controlled tracker-confirmation settings. |
| W&B | 22 synced runs verified against the local JSON. Groups: `detector-analysis-20261119` (16), `detector-metric-sensitivity-20261119` (2), `detector-buffer-analysis-20261119` (4). |

[W&B project](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f) / [Archived L40S comparison](../literature-review.md#controlled-cityflow-results)
