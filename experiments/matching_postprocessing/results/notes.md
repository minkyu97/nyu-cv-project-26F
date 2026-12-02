# Matching research sources

Reviewed November 30, 2026. **[Measured results](README.md)** are kept separately from proposed methods and author-reported benchmarks.

| Method | Status in our experiment | Primary source |
| --- | --- | --- |
| Camera-mean correction | Tested as one component; no reproduction of the complete winning ensemble/UDA system. | [AI City 2021 DMT code and paper](https://github.com/michuanhaohao/AICITY2021_Track2_DMT), pinned commit `50f27363532ae712868ff1ceaf128a3bbec426ac` |
| Cheb-GR | Tested on frozen embeddings; numerical parity checked against the official function. | [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Cheb-GR_Rethinking_K-nearest_Neighbor_Search_in_Re-ranking_for_Person_Re-identification_CVPR_2025_paper.html), [official code](https://github.com/Jinxi-Yang-WHU/Fast-GCR), commit `a3f67722b7c87fe3c4f1e0b80055b9487875a3ad` |
| Graph diffusion | Tested the diffusion component; no full multi-model/multiscale DEx reproduction. | [Dual Embedding Expansion, CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Sebastian_Dual_Embedding_Expansion_for_Vehicle_Re-Identification_CVPRW_2020_paper.pdf) |
| AMES | Not tested; needs local descriptors and transfer from landmark-trained weights. | [ECCV 2024 code/checkpoints](https://github.com/pavelsuma/ames) |
| ANFI | Not tested; training and vehicle adaptation would be required; public implementation/weights were not verified. | [ECCV 2026 paper](https://arxiv.org/abs/2607.25407) |

| Hugging Face candidate | Review outcome |
| --- | --- |
| [apatc SigLIP2-ReID NaFlex](https://huggingface.co/apatc/vehicle_reid_siglip2_naflex_512d) | Its PyTorch weight hash matches the already-used pinned occurra checkpoint, so it is not an independent new baseline. SHA-256: `6733ac3a8343130d0c7db40bc227b38e1c638cdf89e2ef897fd6f90e821e184a`. |
| [VehicleDINO](https://huggingface.co/wms2537/VehicleDINO) | Potential vehicle-trained transfer baseline; not evaluated here. Verify its input preprocessing and training/test split. |
| [salather vehicle DINOv3](https://huggingface.co/salather/hahaton) | Not evaluated here. Internal validation scores require architecture/code and training-data checks before a comparison. |

Published scores use different datasets and protocols. They are not substitutes for measurements under this project's S02/S05 protocol.
