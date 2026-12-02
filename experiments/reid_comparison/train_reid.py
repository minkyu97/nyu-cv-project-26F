import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoImageProcessor

from compare_models import (
    MODEL_CONFIGS,
    load_manifest,
    pad_to_square,
    evaluate_reid,
)


EMBEDDING_DIMS = {
    "dinov2": 384,
    "clip": 512,
    "siglip": 768,
}


def set_seed(seed):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_processor(name):
    """Use the same preprocessing as the pretrained benchmark."""
    checkpoint = MODEL_CONFIGS[name][0]

    processor = AutoImageProcessor.from_pretrained(checkpoint)
    processor.do_resize = True
    processor.size = {"height": 224, "width": 224}

    if hasattr(processor, "do_center_crop"):
        processor.do_center_crop = False

    return processor


class ReIDModel(nn.Module):
    """Trainable visual backbone with an identity classifier."""

    def __init__(self, name, num_classes):
        super().__init__()

        self.name = name
        checkpoint, model_class = MODEL_CONFIGS[name]

        self.backbone = model_class.from_pretrained(checkpoint)

        # Text encoders are not needed for vehicle ReID.
        if name in ["clip", "siglip"]:
            self.backbone.text_model.requires_grad_(False)

        if name == "clip":
            self.backbone.text_projection.requires_grad_(False)

        self.classifier = nn.Linear(
            EMBEDDING_DIMS[name],
            num_classes,
        )

    def encode(self, pixel_values):
        """Extract normalized visual embeddings."""
        if self.name == "dinov2":
            outputs = self.backbone(pixel_values=pixel_values)
            features = outputs.last_hidden_state[:, 0, :]
        else:
            features = self.backbone.get_image_features(
                pixel_values=pixel_values
            )

        return F.normalize(features.float(), dim=-1)

    def forward(self, pixel_values):
        embeddings = self.encode(pixel_values)
        logits = self.classifier(embeddings)

        return embeddings, logits

class VehicleDataset(Dataset):
    """Load vehicle crops and identity labels."""

    def __init__(self, manifest, processor, training=False):
        self.df, self.paths = load_manifest(manifest)
        self.processor = processor
        self.training = training

        identities = sorted(self.df["vehicle_id"].unique())

        self.label_map = {
            identity: i
            for i, identity in enumerate(identities)
        }

        self.labels = [
            self.label_map[v]
            for v in self.df["vehicle_id"]
        ]

        self.cameras = self.df["camera_id"].tolist()
        self.num_classes = len(identities)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as img:
            image = img.convert("RGB")

        if self.training and random.random() < 0.5:
            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        image = pad_to_square(image)

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        )

        return (
            inputs["pixel_values"].squeeze(0),
            self.labels[index],
        )


class IdentityBatchSampler(Sampler):
    """Sample balanced identities with cross-camera examples."""

    def __init__(
        self,
        dataset,
        identities_per_batch=4,
        images_per_identity=4,
        seed=42,
    ):
        self.dataset = dataset
        self.p = identities_per_batch
        self.k = images_per_identity
        self.seed = seed
        self.epoch = 0

        if self.p < 2 or self.k < 2:
            raise ValueError("P and K must both be at least 2")

        self.groups = {}

        for index, label in enumerate(dataset.labels):
            camera = dataset.cameras[index]

            self.groups.setdefault(
                label, {}
            ).setdefault(camera, []).append(index)

        self.identities = [
            label
            for label, cameras in self.groups.items()
            if len(cameras) >= 2
            and sum(map(len, cameras.values())) >= self.k
        ]

        if len(self.identities) < self.p:
            raise ValueError("Not enough eligible identities")

        self.batch_size = self.p * self.k
        self.num_batches = len(dataset) // self.batch_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        for _ in range(self.num_batches):
            batch = []

            selected_ids = rng.sample(
                self.identities, self.p
            )

            for label in selected_ids:
                camera_groups = self.groups[label]
                cameras = list(camera_groups)

                selected_cameras = rng.sample(
                    cameras,
                    min(self.k, len(cameras)),
                )

                selected = [
                    rng.choice(camera_groups[camera])
                    for camera in selected_cameras
                ]

                remaining = [
                    idx
                    for indices in camera_groups.values()
                    for idx in indices
                    if idx not in selected
                ]

                selected.extend(
                    rng.sample(
                        remaining,
                        self.k - len(selected),
                    )
                )

                batch.extend(selected)

            rng.shuffle(batch)
            yield batch

def batch_hard_triplet_loss(embeddings, labels, margin=0.3):
    """Compute triplet loss using the hardest samples in a batch."""

    distances = torch.cdist(
        embeddings.float(),
        embeddings.float(),
        p=2,
    )

    same_identity = labels[:, None] == labels[None, :]

    diagonal = torch.eye(
        len(labels),
        dtype=torch.bool,
        device=labels.device,
    )

    positive_mask = same_identity & ~diagonal
    negative_mask = ~same_identity

    hardest_positive = distances.masked_fill(
        ~positive_mask, float("-inf")
    ).max(dim=1).values

    hardest_negative = distances.masked_fill(
        ~negative_mask, float("inf")
    ).min(dim=1).values

    valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)

    if not valid.any():
        raise ValueError("Batch has no valid triplets")

    loss = F.relu(
        hardest_positive[valid]
        - hardest_negative[valid]
        + margin
    )

    return loss.mean()


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    epoch,
    triplet_weight=1.0,
    margin=0.3,
    max_batches=None,
):
    """Train the visual backbone for one epoch."""

    model.train()

    total_loss = 0.0
    total_ce = 0.0
    total_triplet = 0.0
    total_correct = 0
    total_samples = 0
    num_batches = 0

    start = time.perf_counter()

    for step, (images, labels) in enumerate(loader):

        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(
            enabled=device.startswith("cuda")
        ):
            embeddings, logits = model(images)

            ce_loss = F.cross_entropy(logits, labels)

        triplet_loss = batch_hard_triplet_loss(
            embeddings,
            labels,
            margin=margin,
        )

        loss = ce_loss.float() + triplet_weight * triplet_loss

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_ce += ce_loss.item()
        total_triplet += triplet_loss.item()

        total_correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total_samples += labels.size(0)
        num_batches += 1

        if (step + 1) % 20 == 0 or step == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {step + 1}/{len(loader)} | "
                f"Loss: {loss.item():.4f} | "
                f"CE: {ce_loss.item():.4f} | "
                f"Triplet: {triplet_loss.item():.4f}",
                flush=True,
            )

    if num_batches == 0:
        raise RuntimeError("No training batches processed")

    return {
        "train/loss": total_loss / num_batches,
        "train/ce_loss": total_ce / num_batches,
        "train/triplet_loss": total_triplet / num_batches,
        "train/accuracy": total_correct / total_samples,
        "train/epoch_seconds": time.perf_counter() - start,
    }

def validate(model, loader, dataset, device):
    """Evaluate cross-camera retrieval performance."""

    model.eval()
    features = []

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)

            embeddings = model.encode(images)
            features.append(embeddings.cpu().numpy())

    embeddings = np.concatenate(features).astype("float32")

    metrics = evaluate_reid(embeddings, dataset.df)

    return metrics, embeddings


def benchmark_inference(model, dataset, device):
    """Measure single-image inference using baseline timing rules."""

    model.eval()
    features = []
    total_time = 0.0

    with torch.inference_mode():
        for index in range(len(dataset)):
            image, _ = dataset[index]
            image = image.unsqueeze(0).to(device)

            if device.startswith("cuda"):
                torch.cuda.synchronize()

            start = time.perf_counter()

            embedding = model.encode(image)

            if device.startswith("cuda"):
                torch.cuda.synchronize()

            total_time += time.perf_counter() - start
            features.append(embedding.cpu().numpy()[0])

    embeddings = np.stack(features).astype("float32")

    return embeddings, total_time / len(dataset)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_CONFIGS),
    )

    parser.add_argument(
        "--train-manifest",
        default="data/train_v2/manifest.csv",
    )

    parser.add_argument(
        "--val-manifest",
        default="data/crops_s02_v2/manifest.csv",
    )

    parser.add_argument(
        "--final-manifest",
        default="data/crops_s05_v2/manifest.csv",
    )

    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--p", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--triplet-weight", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")

    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument(
        "--wandb-project",
        default="vehicle-reid-comparison",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = build_processor(args.model)

    train_dataset = VehicleDataset(
        args.train_manifest,
        processor,
        training=True,
    )

    val_dataset = VehicleDataset(
        args.val_manifest,
        processor,
        training=False,
    )

    final_dataset = VehicleDataset(
        args.final_manifest,
        processor,
        training=False,
    )

    train_ids = set(train_dataset.df["vehicle_id"])
    val_ids = set(val_dataset.df["vehicle_id"])
    final_ids = set(final_dataset.df["vehicle_id"])

    if train_ids & val_ids or train_ids & final_ids or val_ids & final_ids:
        raise ValueError("Identity overlap between dataset splits")

    sampler = IdentityBatchSampler(
        train_dataset,
        identities_per_batch=args.p,
        images_per_identity=args.k,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.startswith("cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.p * args.k,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.startswith("cuda"),
    )

    model = ReIDModel(
        args.model,
        train_dataset.num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for p in model.backbone.parameters()
                    if p.requires_grad
                ],
                "lr": args.backbone_lr,
            },
            {
                "params": model.classifier.parameters(),
                "lr": args.head_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=device.startswith("cuda")
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Training identities: {train_dataset.num_classes}")
    print(f"Eligible identities: {len(sampler.identities)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Final evaluation images: {len(final_dataset)}")
    print(f"Batch size: {args.p * args.k}")
    print(f"Trainable parameters: {trainable_params:,}")

    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=(
            f"{args.model}-smoke-test"
            if args.smoke_test
            else f"{args.model}-finetuned"
        ),
        group=args.model,
        job_type=(
            "smoke-test" if args.smoke_test else "fine-tuning"
        ),
        mode="disabled" if args.smoke_test else args.wandb_mode,
        config={
            **vars(args),
            "checkpoint": MODEL_CONFIGS[args.model][0],
            "embedding_dim": EMBEDDING_DIMS[args.model],
            "fine_tuned": True,
            "train_images": len(train_dataset),
            "train_identities": train_dataset.num_classes,
            "trainable_parameters": trainable_params,
            "checkpoint_selection": "S02 mAP",
        },
    )

    best_map = -1.0
    best_epoch = 0
    history = []

    checkpoint_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            epoch,
            triplet_weight=args.triplet_weight,
            margin=args.margin,
            max_batches=args.max_batches,
        )

        val_metrics, _ = validate(
            model,
            val_loader,
            val_dataset,
            device,
        )

        metrics = {
            "epoch": epoch,
            **train_metrics,
            "val/s02/rank1": val_metrics["rank1"],
            "val/s02/mAP": val_metrics["mAP"],
            "val/s02/num_queries": val_metrics["num_queries"],
            "lr/backbone": optimizer.param_groups[0]["lr"],
            "lr/head": optimizer.param_groups[1]["lr"],
        }

        history.append(metrics)
        run.log(metrics)

        pd.DataFrame(history).to_csv(
            output_dir / "training_history.csv",
            index=False,
        )

        print(
            f"Epoch {epoch}: "
            f"Loss={train_metrics['train/loss']:.4f}, "
            f"Rank-1={val_metrics['rank1']:.4f}, "
            f"mAP={val_metrics['mAP']:.4f}",
            flush=True,
        )

        if val_metrics["mAP"] > best_map:
            best_map = val_metrics["mAP"]
            best_epoch = epoch

            torch.save(
                {
                    "model": args.model,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "num_classes": train_dataset.num_classes,
                    "validation_metrics": val_metrics,
                },
                checkpoint_path,
            )

            print("Saved best checkpoint", flush=True)

    print(f"Best epoch: {best_epoch}")
    print(f"Best S02 mAP: {best_map:.4f}")

    if args.smoke_test:
        run.finish()
        print("Smoke test completed successfully!")
        return

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint

    final_results = []

    for scenario, dataset in [
        ("s02", val_dataset),
        ("s05", final_dataset),
    ]:
        embeddings, seconds_per_image = benchmark_inference(
            model,
            dataset,
            device,
        )

        metrics = evaluate_reid(
            embeddings,
            dataset.df,
        )

        np.save(
            output_dir / f"{scenario}_embeddings.npy",
            embeddings,
        )

        result = {
            "model": args.model,
            "scenario": scenario,
            "checkpoint": MODEL_CONFIGS[args.model][0],
            "embedding_dim": embeddings.shape[1],
            "best_epoch": best_epoch,
            **metrics,
            "seconds_per_image": seconds_per_image,
        }

        final_results.append(result)

        run.summary.update({
            f"val/{scenario}/rank1": metrics["rank1"],
            f"val/{scenario}/mAP": metrics["mAP"],
            f"val/{scenario}/num_queries": metrics["num_queries"],
            f"val/{scenario}/inference_ms": seconds_per_image * 1000,
        })

        print(f"{scenario} final results: {result}")

    pd.DataFrame(final_results).to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    run.summary["best_epoch"] = best_epoch
    run.summary["best_s02_mAP"] = best_map

    run.finish()

    print("Fine-tuning and evaluation completed!")


if __name__ == "__main__":
    main()