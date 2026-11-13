| Model (Cosine) | S05 mAP Before Fine-Tuning | S05 mAP After Fine-Tuning | S05 Rank-1 Before Fine-Tuning | S05 Rank-1 After Fine-Tuning |
| --- | ---: | ---: | ---: | ---: |
| SigLIP2-B 384 | 45.18% | **71.46%** | 63.41% | **81.39%** |
| SigLIP2-B 256 | 40.85% | 68.13% | 60.15% | 79.76% |
| DINOv3-B (timm) | 11.94% | 42.89% | 39.63% | 69.14% |
| CLIP-ReID | 32.13% | 41.33% | 56.83% | 65.99% |

| SigLIP2-B 384 (After Fine-Tuning) | S05 mAP | S05 Rank-1 |
| --- | ---: | ---: |
| Cosine | 71.46% | **81.39%** |
| DBA (Selected on S02) | **74.01%** | 80.83% |
