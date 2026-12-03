# Full S02/S05 validation

All 23 cameras: 8,109 S02 frames and 73,845 S05 frames (81,954 total per configuration).
The tracker and evaluator are fixed; external NMS is selected independently on S02 in each scope.

## Comparison with the 8,400-frame subset

| Detector | Subset NMS | Full NMS | Subset S05 IDF1 | Full S05 IDF1 | Change (pp) | Full IDF1 at subset NMS | Subset FPS | Full FPS | Full small-box recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D-FINE-X | 0.4 | 0.4 | 97.30% | 96.84% | -0.46 | 96.84% | 40.6 | 30.5 | 39.56% |
| ECDet-S | 0.6 | 0.4 | 96.67% | 96.82% | +0.15 | 95.79% | 40.3 | 37.8 | 41.77% |
| RT-DETRv4-M | 0.4 | 0.4 | 97.00% | 96.65% | -0.34 | 96.65% | 43.1 | 23.3 | 36.08% |
| RT-DETRv2-R50 | 0.4 | 0.4 | 97.96% | 96.23% | -1.73 | 96.23% | 40.0 | 36.6 | 38.11% |

## Camera coverage and identity errors

| Detector | Original 6 S05 cameras (full clips) | Additional 13 S05 cameras | All 19 S05 cameras | ID switches | Misses | GT-masked FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D-FINE-X | 95.62% | 97.40% | 96.84% | 142 | 271 | 7,995 |
| ECDet-S | 95.16% | 97.58% | 96.82% | 227 | 501 | 5,412 |
| RT-DETRv4-M | 95.04% | 97.40% | 96.65% | 209 | 389 | 7,279 |
| RT-DETRv2-R50 | 95.46% | 96.59% | 96.23% | 245 | 317 | 7,941 |

## Full S05 camera-level IDF1

| Camera | D-FINE-X | ECDet-S | RT-DETRv4-M | RT-DETRv2-R50 |
| --- | ---: | ---: | ---: | ---: |
| S05/c010 | 96.83% | 97.24% | 97.17% | 96.93% |
| S05/c016 | 99.48% | 98.31% | 99.34% | 99.43% |
| S05/c017 | 98.94% | 97.86% | 95.78% | 96.98% |
| S05/c018 | 99.20% | 97.90% | 99.02% | 99.20% |
| S05/c019 | 100.00% | 100.00% | 100.00% | 100.00% |
| S05/c020 | 97.08% | 99.66% | 96.83% | 96.65% |
| S05/c021 | 94.61% | 97.62% | 98.34% | 92.95% |
| S05/c022 | 86.45% | 91.93% | 86.87% | 86.66% |
| S05/c023 | 99.75% | 99.66% | 98.62% | 98.66% |
| S05/c024 | 100.00% | 100.00% | 100.00% | 99.94% |
| S05/c025 | 99.87% | 98.71% | 98.96% | 98.17% |
| S05/c026 | 98.63% | 98.90% | 99.14% | 98.51% |
| S05/c027 | 99.14% | 97.87% | 98.78% | 97.15% |
| S05/c028 | 99.03% | 98.96% | 99.02% | 99.05% |
| S05/c029 | 88.04% | 85.00% | 85.51% | 88.96% |
| S05/c033 | 92.41% | 92.06% | 92.43% | 92.64% |
| S05/c034 | 98.82% | 97.82% | 98.26% | 97.52% |
| S05/c035 | 98.86% | 98.57% | 98.64% | 97.88% |
| S05/c036 | 92.73% | 91.42% | 93.72% | 91.17% |

## Interpretation

FPS measures the warm detector path, not end-to-end throughput. These are diagnostic, GT-masked single-camera IDF1 scores, not official MTMC evaluation. The full validation includes the original subset, so it is not an independent test set. Only the four shortlisted configurations were evaluated in this follow-up.

- RT-DETRv4-M resumed from checksum-verified completed camera results. Its slowest camera (S05/c018, 2.48 FPS) remains in the reported throughput; shared-cluster timing variability limits architecture-only speed claims.
