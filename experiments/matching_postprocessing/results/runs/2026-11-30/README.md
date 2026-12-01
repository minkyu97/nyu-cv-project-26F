# November 30 matching run

**[Current comparison tables](../../README.md)** · [W&B run](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f/runs/w158c54z) · [Reproduction commands](../../../README.md)

| Record | Contents |
| --- | --- |
| [summary.json](summary.json) | 40 S05 rows: 28 primary comparisons, 8 unknown-camera controls, 4 shared-diffusion controls. Raw metrics are fractions in [0, 1]. |
| [selection.json](selection.json) | 180 S02 grid evaluations and frozen per-method choices. |
| [wandb-run.json](wandb-run.json) | Finished-run receipt and server readback verification. |
| [cases.png](cases.png) | Selected first-result fixes and regressions, with GT vehicle/camera IDs. |

## Protocol

| Item | Setting |
| --- | --- |
| Inputs | Frozen fine-tuned embeddings; 450 S02 and 1,779 S05 GT tracklets. |
| Selection | S02 mAP; first candidate wins ties; settings frozen before opening S05. |
| Scoring | Original C5 protocol: exclude every gallery entry from the query camera. |
| Camera mean | Per-camera gallery means; strength selected on S02. |
| Cross-camera DBA | Original C5 k/alpha; keep the gallery vector itself, restrict additional neighbors to other cameras. |
| Cheb-GR | Symmetric joint query/gallery graph, including own-tracklet representations; checked against official Fast-GCR commit `a3f67722b7c87fe3c4f1e0b80055b9487875a3ad`. |
| Graph diffusion | Gallery-only symmetric union kNN, cubic cosine kernel, L1 query seeds, 25 iterations; a DEx component rather than its full ensemble. |
| Timing | Mac CPU, float64, 4 threads; median of 3 repeats; all queries and graph preparation; excludes embedding extraction and metric evaluation. |
| Uncertainty | `delta_95CI_vs_cosine`: 1,000 paired bootstrap resamples of whole vehicle IDs, seed 0. |

## Interpretation limits

- Unknown-camera controls use the already selected correction strength, replace the query's camera mean with the global gallery mean, and remain video-crop queries.
- The fixed-k diffusion control is diagnostic, not a newly selected DINO configuration.
- GT contains one tracklet per camera/vehicle. Real tracker fragmentation can violate the same-camera-negative assumption.
- Front/rear error causes were not established by viewpoint labels.

## Case snapshots

![First-result successes and failures](cases.png)

Vehicle 666 is corrected from vehicle 401; pickup 478 is incorrectly replaced by pickup 443; DINO diffusion replaces SUV 481 with police SUV 363. Candidate IDs come from GT. Visual resemblance alone does not establish a causal explanation. Case indices and scores are stored in `summary.json`.

These files preserve the recorded run. The [current runner](../../../research_matching.py) writes numeric reruns to fresh cache directories; the image and these notes are static snapshots. See the experiment README for rebuilding inputs from the dataset or reusing existing packs.
