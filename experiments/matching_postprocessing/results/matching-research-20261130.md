# Matching: measured findings and research shortlist

Research checked on November 30, 2026. Existing scores are from the recorded November 12/19 runs; Cheb-GR, camera-mean correction and a diffusion component have since been tested in the [November 30 comparison](matching-literature-20261130/README.md). Other candidates remain untested.

## What the completed experiments establish

Fine-tuned SigLIP2-B 384; identical embeddings, 1,779 S05 GT tracklets and cross-camera scoring. Parameters use S02 selection; the camera restriction is an additional controlled ablation. Values are percentages.

| Method | S05 mAP | S05 Rank-1 | Mechanism and measured explanation |
| --- | ---: | ---: | --- |
| Cosine | 71.46 | 81.39 | Reference ranking without neighbor aggregation. |
| Global mean-centering | 71.17 | 81.56 | Subtracts the common gallery direction. It fixes 20 first matches but breaks 17; AP decreases for 789 queries and increases for 521. Common-direction removal does not reliably improve this fine-tuned representation. |
| alphaQE | 72.77 | 80.78 | Moves the query toward nearby gallery vectors. It fixes 33 first matches but breaks 44. Increasing k from 2 to 20 at full strength reduces Rank-1 from 81.90 to 73.92; more neighbors introduce more incorrect identities. |
| DBA | 74.01 | 80.83 | Averages each gallery vector with its neighbors. AP improves for 880 queries and worsens for 568, while 75 first matches are fixed and 85 are broken. Deeper-list improvement and first-result regression can occur together. |
| k-reciprocal | 73.82 | 80.33 | Uses mutual-neighbor context and Jaccard distance. Mutual proximity does not establish identical vehicle identity: 55 first matches are fixed and 74 broken. |
| DBA, other-camera neighbors | **75.41** | **82.07** | Keeps the gallery vector itself and takes five additional neighbors from other cameras. Neighbor identity purity rises from 59.90 to 62.65; 45 first matches are fixed and 23 broken relative to ordinary DBA. |

| Diagnostic | Observation | Interpretation and limit |
| --- | --- | --- |
| Representation quality | Fine-tuning raises SigLIP2-B 384 cosine mAP from 45.18 to 71.46 and top-2 gallery neighbor purity from 49.10 to 72.85. | Neighbor methods receive better identity evidence after training. This does not isolate which visual cues were learned. |
| Backbone dependence | After training, top-2 purity is 72.85 for SigLIP2-B 384, 71.14 for SigLIP2-B 256, 55.51 for CLIP-ReID and 52.19 for DINOv3-B. | Averaging unreliable neighbors can reinforce a different vehicle. The DINOv3 result describes our timm adapter, pooling and training recipe, not all DINOv3 configurations. |
| GT gallery structure | One tracklet exists per camera and vehicle ID. | Every *other* same-camera tracklet is a negative in this evaluation. This assumption can fail when a real tracker fragments one vehicle into multiple tracklets. |
| Query-gallery overlap | alphaQE includes the query's own gallery tracklet for every SigLIP2-B 384 query. Excluding it changes mAP/Rank-1 to 71.26/77.97. | Include a separate external-query control before transferring the result to an uploaded query photo. |
| Front/rear explanation | The existing analysis does not label viewpoints. | Front-to-rear difficulty is a hypothesis, not an established explanation for the remaining errors. Audit a fixed viewpoint-labeled subset. |

Measured evidence: [analysis and cases](matching-analysis-20261119/README.md), [raw summary](matching-analysis-20261119/summary.json), [training comparison](s05-comparison.md).

## Papers and competition methods worth comparing

The expected benefits below are hypotheses for our data. Published benchmark scores use different datasets/protocols and cannot be ranked against our S05 scores.

| Priority | Method and primary source | What differs | Why it fits our findings | Failure mode / implementation requirement |
| --- | --- | --- | --- | --- |
| 1 | [Cheb-GR, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Cheb-GR_Rethinking_K-nearest_Neighbor_Search_in_Re-ranking_for_Person_Re-identification_CVPR_2025_paper.html); [official code](https://github.com/Jinxi-Yang-WHU/Fast-GCR) | Selects neighbors with an adaptive distance threshold rather than a fixed k, then refines features through graph propagation. | Our large-k expansion includes more wrong vehicles. Adaptive neighborhoods directly test whether a fixed neighbor count causes avoidable contamination. Reuses frozen embeddings. | The paper evaluates person Re-ID. A dense cluster of similar but different cars can still produce incorrect neighbors. Select thresholds/rounds on S02. |
| 2 | [DMT, AI City Challenge 2021 Track 2 winner](https://github.com/michuanhaohao/AICITY2021_Track2_DMT); [paper](https://openaccess.thecvf.com/content/CVPR2021W/AICity/papers/Luo_An_Empirical_Study_of_Vehicle_Re-Identification_on_the_AI_City_CVPRW_2021_paper.pdf) | Includes camera-mean subtraction, inter-camera fusion, and separate camera/orientation distance corrections. | Our camera-restricted DBA improves both metrics. Test whether camera-specific offsets remain after fine-tuning, beyond the existing global mean-centering baseline. | Start with camera-mean subtraction alone; the full winning system also includes UDA and an ensemble. Camera means can contain identity/population information. Separate orientation models require training. |
| 3 | [Dual Embedding Expansion, CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Sebastian_Dual_Embedding_Expansion_for_Vehicle_Re-Identification_CVPRW_2020_paper.pdf) | Compares tracklet expansion, DBA, k-reciprocal and graph diffusion; full DEx also combines models/scales. | Diffusion can use chains of supporting neighbors when direct query-candidate similarity is weak. Compare diffusion alone on the frozen features before introducing multi-model/multi-scale extraction. | Wrong graph edges propagate errors. In this paper, DBA raises validation mAP from 72.4 to 76.9 while Rank-1 drops from 87.9 to 86.1. The diffusion combination also trails the k-reciprocal combination on the competition test, despite its validation advantage. |
| 4 | [AMES, ECCV 2024](https://github.com/pavelsuma/ames) | A learned pairwise re-ranker compares local descriptors from two images. Official pretrained weights are available. | Could distinguish look-alike cars using visible local details instead of only whole-image vectors. | Requires new local-descriptor extraction; published checkpoints are trained on GLDv2 landmarks. Domain shift and absent shared parts across front/rear views may limit transfer. |
| Further research | [ANFI, ECCV 2026](https://arxiv.org/abs/2607.25407) | Learns both affinity and discrepancy relations, with supervision designed for noisy neighbors. | Directly addresses the tendency to pull toward incorrect neighbors, which our DBA audit exposes. | Requires training and adaptation from person Re-ID. Public weights/code were not verified in this review; lower immediate reproducibility than Cheb-GR. |

Official implementations inspected locally: Fast-GCR commit `a3f67722b7c87fe3c4f1e0b80055b9487875a3ad`; DMT commit `50f27363532ae712868ff1ceaf128a3bbec426ac`. Inspection establishes availability, not successful reproduction.

## Hugging Face checkpoint checks

These are embedding backbones, so changing one also changes the input to post-processing. Compare them separately from tests that keep the embedding fixed.

| Candidate | Verified availability / evidence | Decision |
| --- | --- | --- |
| [apatc/SigLIP2-ReID NaFlex 512d](https://huggingface.co/apatc/vehicle_reid_siglip2_naflex_512d) | Public PyTorch and ONNX exports. PyTorch weight SHA-256 is identical to our pinned `occurra/vehicle_reid_siglip2_naflex_512d` checkpoint: `6733ac3a8343130d0c7db40bc227b38e1c638cdf89e2ef897fd6f90e821e184a`. ONNX file hashes differ. | Existing public-model baseline, not a new independent PyTorch model. Do not count it twice. |
| [wms2537/VehicleDINO](https://huggingface.co/wms2537/VehicleDINO) | Public DINOv2/LoRA multitask model with a 256-dimensional Re-ID output. The author reports VeRi-776 training and 61.1 mAP / 86.1 Rank-1. | A vehicle-trained transfer baseline. Use only its Re-ID output for the comparison; verify preprocessing and the author's split before interpreting published scores. No CityFlow advantage has been established. |
| [salather/hahaton](https://huggingface.co/salather/hahaton) | Public DINOv3-B/L vehicle checkpoints. Card reports 81.43 mAP before and 84.81 with flip TTA plus k-reciprocal for the L model on an internal 1,718-query validation split. SourceCraft implementation is referenced. | A lower-confidence transfer candidate: verify architecture code, training-data provenance and loading before scheduling a run. These are not CityFlow S05 results. |

Metadata checked: apatc revision `870db6219a63ab2bd1d9ff677e52fa8d4792a616`; pinned occurra revision `643113dadc18d2b5ad4ff4d7647982542151c4ed`; VehicleDINO revision `c6c01d077edd6bcd7a4f8b546d6788707ac86463`; hahaton revision `26489cc1a8eacbdf3d80400c1785806aae3e282e`.

## Comparison protocol for the next runs

| Comparison | Fixed inputs | Select on S02 | Report on S05 |
| --- | --- | --- | --- |
| Post-processing | Same SigLIP2-B 384 fine-tuned embeddings, query/gallery and same-camera exclusion; cosine and other-camera DBA references | Neighborhood threshold/count, blend weight, propagation rounds | mAP, Rank-1, fixed/broken first matches, neighbor purity, added runtime and memory |
| Camera correction | Same embeddings; camera IDs available under this benchmark protocol | Camera-mean subtraction strength, alone and before the existing DBA | Overall metrics and per-camera changes; discuss unknown query-camera handling separately |
| New embedding model | Same crop indexes, query/gallery construction and evaluation | Checkpoint/preprocessing and method parameters; freeze before S05 | Cosine first, then the same post-processing comparisons; include feature-extraction time |
| Error explanation | A fixed subset with front/rear/side labels; GT identity used only for scoring/diagnostics | Define buckets and criteria before inspecting final differences | Same-view versus cross-view changes, look-alike false positives and both improved and regressed examples |
