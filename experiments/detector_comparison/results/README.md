# Results index

The [experiment README](../README.md) is the authoritative summary. The directories below keep raw evidence, supporting analyses and historical runs separate.

| Directory | Contents |
| --- | --- |
| [`benchmark/`](benchmark/) | Initial ten-model 8,400-frame benchmark: [detailed report](benchmark/details.md), [summary JSON](benchmark/summary.json), [provenance](benchmark/provenance.json), raw [subset](benchmark/runs/full/) and [screen](benchmark/runs/screen/) per-model reports. |
| [`full-validation/`](full-validation/) | Four-model 81,954-frame follow-up: [comparison and camera-level report](full-validation/README.md), [summary JSON](full-validation/summary.json), [provenance](full-validation/provenance.json), [dataset manifest](full-validation/dataset-manifest.json) and [raw per-model reports](full-validation/runs/). |
| [`diagnostics/`](diagnostics/) | [Same-vehicle identity evidence](diagnostics/identity/), [earlier NMS and runtime analysis](diagnostics/prior-analysis/report.md), [literature review](diagnostics/literature-review.md) and [localization audit](diagnostics/localization-audit.json). |
| [`tracker/`](tracker/) | [Fixed-box gap recovery](tracker/gap-recovery.json), a separate secondary experiment. |
| [`figures/`](figures/) | Accuracy/throughput chart and same-frame images used in the reports. |
| [`archive/`](archive/) | Initial reproduction and original L40S shortlist. Retained as historical evidence, not used as the primary ranking. |

The benchmark JSONs store per-camera metrics, timing, NMS settings, input hashes and checkpoint provenance. The `.npy` detection cache is kept outside Git. See [reproduction instructions](../REPRODUCE.md) to replay from the cache without inference.
