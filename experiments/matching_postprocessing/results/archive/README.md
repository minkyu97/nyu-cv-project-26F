# Historical results

**[Current comparison tables](../README.md)**

These raw JSON records are preserved for traceability. They use earlier public checkpoints, adapters or exploratory configurations and should not be mixed with the four-backbone fine-tuned comparison.

| Group | Records |
| --- | --- |
| Original public baselines | [SigLIP2-B](siglip2-base.json), [extended SigLIP2-B](extended-siglip2-base.json), [CLIP-ReID](clip-reid.json), [extended CLIP-ReID](extended-clip-reid.json) |
| Public vehicle SigLIP2-ReID | [MPS PyTorch](siglip2-reid-mps.json), [L40S ONNX](siglip2-reid-l40s.json) |
| Alternative preprocessing/checkpoints | [NaFlex](siglip2-base-naflex-mps.json), [extended NaFlex](extended-siglip2-naflex.json), [DINOv2-S](dinov2-small-mps.json) |
| Exploratory fusion | [Base-model fusion](fusion-base-models.json), [Vehicle Re-ID fusion](fusion-with-reid.json) |

Inspect each record's provenance before comparing scores. The older SigLIP2-B record and later extended run have an unresolved embedding difference. Historical alternative-matching/fusion code is available in commits `e2f84ba` and `a39515e`. The runtime reference registry remains at [reference-metrics.json](../reference-metrics.json).
