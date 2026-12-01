| Model (Cosine) | S05 mAP Before Fine-Tuning | S05 mAP After Fine-Tuning | S05 Rank-1 Before Fine-Tuning | S05 Rank-1 After Fine-Tuning |
| --- | ---: | ---: | ---: | ---: |
| SigLIP2-B 384 | 45.18% | **71.46%** | 63.41% | **81.39%** |
| SigLIP2-B 256 | 40.85% | 68.13% | 60.15% | 79.76% |
| DINOv3-B (timm) | 11.94% | 42.89% | 39.63% | 69.14% |
| CLIP-ReID | 32.13% | 41.33% | 56.83% | 65.99% |

| SigLIP2-B 384 (After Fine-Tuning) | S05 mAP | S05 Rank-1 |
| --- | ---: | ---: |
| Cosine | 71.46% | 81.39% |
| DBA | 74.01% | 80.83% |
| Cross-camera DBA | 75.41% | 82.07% |
| Camera mean | 75.02% | 83.59% |
| Camera mean + cross-camera DBA | 77.18% | 83.02% |
| Cheb-GR | 71.99% | 81.34% |
| Graph diffusion | 74.67% | 82.24% |
| Camera mean, query camera unknown | 73.88% | 82.24% |
| Camera mean + cross-camera DBA, query camera unknown | 76.69% | 82.46% |
