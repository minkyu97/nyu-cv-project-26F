# Vehicle ReID Model Comparison (9.3.3)

This experiment compares DINOv2, CLIP, and SigLIP for cross-camera vehicle re-identification (ReID). Each model is evaluated using pretrained weights and after fine-tuning on the AI City Challenge dataset.

The goal is to select an embedding model that provides strong cross-camera retrieval accuracy while maintaining reasonable inference latency.

## 1. Models

| Model | Pretrained checkpoint | Embedding dimension |
|---|---|---:|
| DINOv2-small | facebook/dinov2-small | 384 |
| CLIP ViT-B/32 | openai/clip-vit-base-patch32 | 512 |
| SigLIP-base | google/siglip-base-patch16-224 | 768 |

DINOv2 uses the CLS token as its image representation. CLIP and SigLIP use their projected image features.

All embeddings are L2-normalized and compared using cosine similarity.

## 2. Dataset

The experiments use the AI City Challenge 2022 Track 1 MTMC Tracking dataset.

| Scenario | Purpose | Crops | Vehicle identities | Cameras |
|---|---|---:|---:|---:|
| S01 | Training | 3,905 | 95 | 5 |
| S03 | Training | 1,001 | 18 | 6 |
| S04 | Training | 3,784 | 71 | 25 |
| S02 | Checkpoint selection | 461 | 145 | 4 |
| S05 | Held-out validation | 3,754 | 336 | 19 |

The combined training dataset contains 8,690 crops from 184 vehicle identities.

Vehicle identities are prefixed with their scenario names to prevent label collisions across scenarios.

S02 is used to select the best checkpoint for each model. S05 is used for the final held-out validation comparison. S05 is not an independent official test set.

### Crop Sampling

Ground-truth bounding boxes are used to extract vehicle crops.

Training crops:

- Frame stride: 5
- Maximum crops per vehicle-camera track: 20

Validation crops:

- Frame stride: 30
- Maximum crops per vehicle-camera track: 3

Frames are sampled evenly across each track rather than selecting only the first eligible frames.

### Image Preprocessing

Following code review, image preprocessing was standardized across all three models:

- Pad vehicle crops to a square using neutral gray padding.
- Resize images to 224 x 224.
- Disable center cropping.
- Preserve model-specific normalization settings.

This avoids removing potentially important vehicle features through center cropping and preserves the original aspect ratio before resizing.

The revised S05 dataset contains the same number of crops as the original dataset, with 742 samples replaced through the updated sampling procedure.

## 3. Evaluation Methodology

Each vehicle image is used as a query and compared against images from other cameras within the same scenario.

Images from the query camera are excluded from retrieval. Queries without an eligible cross-camera positive match are excluded from the evaluation.

The revised evaluation contains:

- S02: 443 valid queries
- S05: 3,747 valid queries

### Metrics

- Rank-1: Percentage of queries whose highest-ranked gallery image has the correct vehicle identity.
- mAP: Mean Average Precision across eligible queries.
- Inference latency: Average model inference time per image.

Inference timing includes the model forward pass and embedding normalization. Image loading, preprocessing, and device transfers are excluded.

CUDA synchronization is performed before and after timed GPU operations.

## 4. Fine-tuning

All three models are fine-tuned using the same training dataset, sampling strategy, loss functions, and hyperparameters.

The visual encoder is updated during training. For CLIP and SigLIP, the text encoder remains frozen.

A linear classification head predicts the 184 training vehicle identities. The classification head is used during training but is not required for retrieval.

### Identity-balanced Sampling

Each training batch contains four vehicle identities and four images per identity.

The sampler selects images from multiple cameras when available, allowing the model to learn cross-camera vehicle representations.

Training batches are sampled repeatedly across each epoch rather than representing a strict single pass through every image.

### Loss Function

The training objective combines identity classification loss and batch-hard triplet loss:

    L = L_cross_entropy + lambda * L_triplet

Cross-entropy loss encourages correct vehicle identity classification.

Batch-hard triplet loss encourages embeddings from the same vehicle to be closer together than embeddings from different vehicles.

The triplet loss uses Euclidean distances between normalized embeddings.

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Identities per batch (P) | 4 |
| Images per identity (K) | 4 |
| Batch size | 16 |
| Batches per epoch | 543 |
| Optimizer | AdamW |
| Backbone learning rate | 1e-5 |
| Classification head learning rate | 1e-4 |
| Weight decay | 0.01 |
| Triplet loss weight | 1.0 |
| Triplet margin | 0.3 |
| Gradient clipping | 1.0 |
| Training augmentation | Random horizontal flip |
| Mixed precision | FP16 on CUDA |
| Random seed | 42 |
| Checkpoint selection | Highest S02 mAP |

All three models completed 10 training epochs.

## 5. Results

### S02 Validation

| Model | Pretrained Rank-1 | Fine-tuned Rank-1 | Pretrained mAP | Fine-tuned mAP |
|---|---:|---:|---:|---:|
| DINOv2 | 3.39% | 47.18% | 3.32% | 51.60% |
| CLIP | 10.61% | 40.86% | 11.11% | 47.03% |
| SigLIP | 27.99% | 70.88% | 29.87% | 73.82% |

SigLIP achieved the highest Rank-1 accuracy and mAP on S02, both before and after fine-tuning.

### S05 Held-out Validation

| Model | Pretrained Rank-1 | Fine-tuned Rank-1 | Pretrained mAP | Fine-tuned mAP |
|---|---:|---:|---:|---:|
| DINOv2 | 13.26% | 35.74% | 2.98% | 15.21% |
| CLIP | 11.08% | 28.82% | 3.50% | 13.05% |
| SigLIP | 39.63% | 54.44% | 15.22% | 31.40% |

All three models improved after fine-tuning.

SigLIP remained the strongest model on the held-out S05 scenario.

### S05 Improvement After Fine-tuning

Improvements are reported in percentage points.

| Model | Rank-1 improvement | mAP improvement |
|---|---:|---:|
| DINOv2 | +22.47 pp | +12.23 pp |
| CLIP | +17.75 pp | +9.54 pp |
| SigLIP | +14.81 pp | +16.18 pp |

DINOv2 achieved the largest absolute Rank-1 improvement, while SigLIP achieved the largest absolute mAP improvement.

Fine-tuned SigLIP more than doubled its pretrained S05 mAP.

### Checkpoint Selection

| Model | Selected epoch | S02 Rank-1 | S02 mAP |
|---|---:|---:|---:|
| DINOv2 | 4 | 47.18% | 51.60% |
| CLIP | 5 | 40.86% | 47.03% |
| SigLIP | 3 | 70.88% | 73.82% |

Training accuracy continued increasing after the selected epochs, while validation mAP did not consistently improve.

This suggests some overfitting to the training identities and supports selecting checkpoints using validation retrieval performance instead of the final training epoch.

### GPU Inference Latency

Average inference time in milliseconds per image.

| Model | S02 pretrained | S02 fine-tuned | S05 pretrained | S05 fine-tuned |
|---|---:|---:|---:|---:|
| DINOv2 | 13.59 | 13.01 | 13.18 | 13.07 |
| CLIP | 8.79 | 8.79 | 8.79 | 8.61 |
| SigLIP | 9.79 | 12.30 | 9.86 | 10.48 |

CLIP provides the lowest inference latency, but its retrieval accuracy is substantially lower than SigLIP.

Fine-tuned SigLIP provides the strongest retrieval performance while maintaining approximately 10.48 ms inference latency per image on S05.

Fine-tuning does not change the embedding dimensions or require the training classification head during retrieval.

## 6. Original Pretrained Baseline

The original experiments used model-default preprocessing and the first three eligible frames per vehicle-camera track.

These results are retained for historical comparison and should not be used as the primary fine-tuning baseline.

### Original S05 Results

| Model | Rank-1 | mAP | CPU (ms/image) | GPU (ms/image) |
|---|---:|---:|---:|---:|
| DINOv2 | 12.60% | 3.13% | 211 | 12.48 |
| CLIP | 12.12% | 3.70% | 145 | 8.30 |
| SigLIP | 38.16% | 15.32% | 427 | 9.63 |

### Original S03 Results

| Model | Rank-1 | mAP | CPU (ms/image) | GPU (ms/image) |
|---|---:|---:|---:|---:|
| DINOv2 | 21.02% | 17.98% | 245 | 14.39 |
| CLIP | 34.39% | 26.61% | 138 | 8.79 |
| SigLIP | 76.43% | 52.83% | 414 | 9.34 |

The original S03 evaluation used 157 crops from 18 vehicle identities across six cameras.

S03 is part of the revised training dataset and is not used for the final fine-tuned validation comparison.

The original CPU and GPU experiments were conducted on different machines. Their latency differences are cross-machine comparisons rather than controlled hardware-only speedups.

## 7. Experiment Tracking

Weights & Biases was used to track the revised pretrained evaluations and fine-tuning experiments.

Project dashboard:

https://forge.coreweave.com/wandb/ws2301-new-york-university/vehicle-reid-comparison

| Model | Pretrained run ID | Fine-tuned run ID |
|---|---|---|
| DINOv2 | hfix5fo8 | iwdmkadk |
| CLIP | ciyaanbs | 2fl8xdo6 |
| SigLIP | enfe4kei | w4xyz1j0 |

Training runs record:

- Total training loss
- Cross-entropy loss
- Triplet loss
- Training classification accuracy
- Training time per epoch
- S02 validation Rank-1 and mAP
- Learning rates
- Selected checkpoint epoch
- Final S02 and S05 evaluation results

W&B entity, project, and logging mode are configurable through command-line arguments.

Dataset images and model checkpoints are not uploaded to W&B.

## 8. Hardware and Environment

### GPU Environment

The revised pretrained evaluations and fine-tuning experiments were conducted on the NYU CIMS CUDA2 server.

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 Ti |
| GPU memory | 11 GB |
| PyTorch | 2.14.1+cu126 |
| Torchvision | 0.29.1+cu126 |
| Transformers | 4.44.2 |
| W&B | 0.31.2 |

### Local Environment

The local development environment uses the dependencies defined in pyproject.toml and uv.lock.

| Component | Configuration |
|---|---|
| CPU | Apple M1 |
| PyTorch | 2.2.2 |
| Torchvision | 0.17.2 |
| Transformers | 4.44.2 |
| NumPy | 1.26.4 |
| W&B | 0.31.2 |

The local environment and CUDA2 environment use different PyTorch and Torchvision builds. The GPU environment must use versions compatible with the available CUDA installation.

## 9. Reproduction

Run the following commands from experiments/reid_comparison.

Install the local dependencies:

```bash
uv sync --locked
```

For GPU training, use a CUDA-compatible Python environment with the required dependencies installed.

The AI City dataset must be downloaded separately and placed at:

    ../../dataset/AICity22_Track1_MTMC_Tracking

Alternatively, provide the dataset path using the --dataset argument.

### Prepare Training Crops

```bash
for scenario in S01 S03 S04; do
    uv run python prepare_dataset.py \
        --split train \
        --scenario "$scenario" \
        --stride 5 \
        --max-per-track 20 \
        --output "data/train_v2/$scenario"
done
```

Combine the training manifests:

```bash
uv run python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("data/train_v2")

frames = [
    pd.read_csv(root / scenario / "manifest.csv", dtype=str)
    for scenario in ["S01", "S03", "S04"]
]

manifest = pd.concat(frames, ignore_index=True)

assert not manifest["image_path"].duplicated().any()

manifest.to_csv(root / "manifest.csv", index=False)

print("Training crops:", len(manifest))
print("Vehicle identities:", manifest["vehicle_id"].nunique())
PY
```

### Prepare Validation Crops

```bash
for scenario in S02 S05; do
    name=$(echo "$scenario" | tr '[:upper:]' '[:lower:]')

    uv run python prepare_dataset.py \
        --split validation \
        --scenario "$scenario" \
        --stride 30 \
        --max-per-track 3 \
        --output "data/crops_${name}_v2"
done
```

### Evaluate Pretrained Models

```bash
for scenario in s02 s05; do
    uv run python compare_models.py \
        --manifest "data/crops_${scenario}_v2/manifest.csv" \
        --models dinov2 clip siglip \
        --output "results/pretrained_v2/$scenario"
done
```

### Fine-tune All Three Models

Run the following in a CUDA-compatible environment:

```bash
for model in dinov2 clip siglip; do
    python -u train_reid.py \
        --model "$model" \
        --train-manifest data/train_v2/manifest.csv \
        --val-manifest data/crops_s02_v2/manifest.csv \
        --final-manifest data/crops_s05_v2/manifest.csv \
        --epochs 10 \
        --p 4 \
        --k 4 \
        --backbone-lr 1e-5 \
        --head-lr 1e-4 \
        --weight-decay 0.01 \
        --triplet-weight 1.0 \
        --margin 0.3 \
        --workers 2 \
        --seed 42 \
        --wandb-project vehicle-reid-comparison \
        --wandb-mode online \
        --output "results/finetuned_v2/$model"
done
```

Authenticate with W&B before running online experiments. Use --wandb-entity to specify an account or team when needed.

To train without W&B logging, use --wandb-mode disabled.

### Smoke Test

A short training run can be used to verify the training pipeline before launching full experiments.

```bash
python -u train_reid.py \
    --model siglip \
    --epochs 1 \
    --max-batches 5 \
    --smoke-test \
    --output results/smoke_test_training/siglip
```

Smoke tests automatically disable W&B logging.

## 10. Result Files

Primary pretrained results:

- results/pretrained_v2/s02/model_comparison.csv
- results/pretrained_v2/s05/model_comparison.csv

Fine-tuned results:

- results/finetuned_v2/dinov2/
- results/finetuned_v2/clip/
- results/finetuned_v2/siglip/

Each fine-tuned model directory contains a committed model_comparison.csv and training_history.csv.

Running the training script also generates:

- best_model.pt
- s02_embeddings.npy
- s05_embeddings.npy

Model checkpoints, embeddings, datasets, and local training logs are excluded from Git and must be generated locally.

Original pretrained results are retained in results/s03/, results/s05/, and results/gpu_sync/.

## 11. Limitations

- Evaluation uses ground-truth vehicle crops rather than detector-generated bounding boxes.
- S02 is used for checkpoint selection and is not an independent test set.
- S05 is held-out validation, not the official test set.
- Training and evaluation use a single random seed.
- Scenario-prefixed labels prevent label collisions but do not independently verify physical vehicle identity separation across scenarios.
- Inference latency excludes preprocessing, image loading, device transfers, detection, tracking, and nearest-neighbor search.
- GPU timing measurements may vary with shared server load.
- The configurable W&B arguments were added after the completed training runs and verified through compilation and CLI checks.
- Further evaluation is needed to determine generalization to detector-generated crops and other vehicle datasets.

## 12. Conclusion

Fine-tuning improves cross-camera vehicle retrieval performance for DINOv2, CLIP, and SigLIP.

SigLIP achieves the highest Rank-1 accuracy and mAP on both validation scenarios. On S05, fine-tuning improves its Rank-1 accuracy from 39.63% to 54.44% and its mAP from 15.22% to 31.40%.

Based on its retrieval performance and inference latency, fine-tuned SigLIP is recommended as the vehicle embedding model for the current project.

Nearest-neighbor indexing is evaluated separately in the FAISS indexing throughput benchmark (9.3.7).
