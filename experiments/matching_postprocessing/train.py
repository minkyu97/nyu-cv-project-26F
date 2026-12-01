"""Fine-tune the last transformer blocks for CityFlow vehicle Re-ID."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms import v2
import wandb

from embed import MODELS, TRAINABLE, build_backbone
from evaluate import TRAIN_SPLITS, evaluate, tracklet_features
from reproduce import SOURCE_COMMIT, sha256

TRAIN = TRAIN_SPLITS
VAL = "S02"
HERE = Path(__file__).resolve().parent


def load_split(crops, splits, size):
    def read(row):
        with Image.open(crops / row["path"]) as image:
            return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))

    images, rows = [], []
    with ThreadPoolExecutor(8) as pool:
        for scene in splits:
            index = json.loads((crops / f"index_{scene}.json").read_text())
            images.extend(pool.map(read, index))
            rows.extend(index)
    return np.stack(images), rows


def val_map(model, images, rows, mean, std):
    # The original trainer chooses the epoch using uniform gallery pooling on S02.
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        features = []
        for batch in np.array_split(images, range(128, len(images), 128)):
            x = (torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255 - mean) / std
            features.append(F.normalize(model(x.cuda()).float(), dim=1).cpu().numpy())
    embeddings = np.concatenate(features)
    tracks, queries, _ = tracklet_features(rows, embeddings)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["cam"], row["tid"]].append(i)
    gallery = np.stack([embeddings[indices].mean(0) for indices in groups.values()])
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    model.train()
    return evaluate(tracks, queries, gallery)["mAP"]


def train(args, run, config):
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model, size, norm = build_backbone(args.base, MODELS[args.base][1])
    mean, std = (torch.tensor(x).view(1, 3, 1, 1) for x in norm)
    images, rows = load_split(args.crops, TRAIN, size + 16)
    # CityFlow identities are scoped to each scene. Each training ID needs multiple cameras.
    ids = [(TRAIN.index(row["scen"]), row["tid"]) for row in rows]
    labels = {key: i for i, key in enumerate(sorted(set(ids)))}
    y = np.array([labels[key] for key in ids])
    by_id = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        by_id[y[i]][row["cam"]].append(i)
    eligible = [key for key, cameras in by_id.items() if len(cameras) >= 2]
    pools = defaultdict(list)
    for i, label in enumerate(y):
        pools[label].append(i)
    print(f"train: {len(images)} crops, {len(labels)} IDs ({len(eligible)} multi-camera)", flush=True)
    run.config.update(dict(train_crops=len(images), train_ids=len(labels), cross_camera_ids=len(eligible)))
    aug = v2.Compose([v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.8, 1.25), antialias=True),
                      v2.RandomHorizontalFlip(), v2.ColorJitter(0.25, 0.25, 0.2, 0.03)])
    erase = v2.RandomErasing(p=0.5, scale=(0.02, 0.2), value=0)

    def batch():
        selected = []
        for label in random.sample(eligible, args.identities):
            cameras = list(by_id[label].values())
            choices = [random.choice(camera) for camera in random.sample(cameras, len(cameras))]
            while len(choices) < args.crops_per_id:
                choices.append(random.choice(pools[label]))
            selected.extend(choices[:args.crops_per_id])
        x = torch.from_numpy(images[selected]).permute(0, 3, 1, 2)
        x = torch.stack([erase((aug(im).float() / 255 - mean[0]) / std[0]) for im in x])
        return x.cuda(), torch.from_numpy(y[selected]).cuda()

    frozen = {id(p) for block in list(model.blocks)[:-args.unfreeze] for p in block.parameters()}
    early = ("embed", "conv1", "patch", "positional", "pos_embed", "class_embedding", "cls_token",
             "reg_token", "ln_pre", "pre_layrnorm", "text")
    for name, param in model.named_parameters():
        param.requires_grad_(id(param) not in frozen and not any(key in name for key in early))
    model = model.cuda()
    with torch.no_grad():
        dim = model(torch.zeros(2, 3, size, size, device="cuda")).shape[1]
    neck = torch.nn.BatchNorm1d(dim).cuda()
    neck.bias.requires_grad_(False)
    classifier = torch.nn.Linear(dim, len(labels), bias=False).cuda()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": list(neck.parameters()) + list(classifier.parameters()), "lr": args.lr_head},
    ], weight_decay=1e-4)
    total = args.epochs * args.iters
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / args.iters) * 0.5 * (1 + math.cos(math.pi * step / total)))
    val_images, val_rows = load_split(args.crops, (VAL,), size)
    history = []
    best, best_epoch = -1.0, 0
    weights = args.out / "weights"
    weights.mkdir(exist_ok=True)
    checkpoint = weights / f"{TRAINABLE[args.base]}.pt"
    started = perf_counter()
    for epoch in range(args.epochs + 1):
        start, losses = perf_counter(), []
        if epoch:
            for _ in range(args.iters):
                x, lab = batch()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    features = model(x).float()
                    normalized = F.normalize(features)
                    distance = torch.cdist(normalized, normalized)
                    same = lab[:, None] == lab[None]
                    hard_pos = (distance * same).max(1).values
                    hard_neg = (distance + 1e3 * same).min(1).values
                    loss = F.cross_entropy(classifier(neck(features)), lab, label_smoothing=0.1)
                    loss = loss + F.softplus(hard_pos - hard_neg).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
        score = val_map(model, val_images, val_rows, mean, std)
        metrics = {"epoch": epoch, "val/S02_mAP": score, "epoch_seconds": perf_counter() - start,
                   "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3}
        if losses:
            metrics["train/loss"] = float(np.mean(losses))
        history.append(metrics)
        if score > best:
            best, best_epoch = score, epoch
            state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            pending = checkpoint.with_suffix(".tmp")
            torch.save(dict(base=args.base, revision=MODELS[args.base][1], state_dict=state,
                            epoch=best_epoch, val_mAP=best), pending)
            pending.replace(checkpoint)
            del state
        (args.out / "training.json").write_text(json.dumps(
            dict(config=config, history=history, best_epoch=best_epoch, best_val_mAP=best), indent=2))
        run.log(metrics)
        print(f"epoch {epoch:02d}/{args.epochs}  S02 mAP {score:.4f}  {metrics['epoch_seconds']:.1f}s", flush=True)
    run.summary.update({"best_epoch": best_epoch, "best_S02_mAP": best,
                        "training_seconds": perf_counter() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", choices=TRAINABLE, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--unfreeze", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--identities", type=int, default=16)
    parser.add_argument("--crops-per-id", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.iters, args.unfreeze) < 1 or min(args.identities, args.crops_per_id) < 2:
        parser.error("positive epochs, iterations, unfreeze and PK batch dimensions of at least 2 are required")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error(f"--out must be a new or empty directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.8)

    config = dict(vars(args), crops=str(args.crops), out=str(args.out), seed=0, train_scenes=TRAIN,
                  validation_scene=VAL, test_scene="S05", amp_dtype="bfloat16", gpu=torch.cuda.get_device_name(),
                  hub_repo=MODELS[args.base][0], hub_revision=MODELS[args.base][1],
                  reference_commit=SOURCE_COMMIT, training_sha256=sha256(Path(__file__)),
                  lock_sha256=sha256(HERE / "uv.lock"),
                  index_sha256={s: sha256(args.crops / f"index_{s}.json")
                                for s in (*TRAIN, VAL, "S05")}, slurm_job_id=os.getenv("SLURM_JOB_ID"))
    tracking = dict(project=os.getenv("WANDB_PROJECT", "nyu-cv-project-26f"), group="matching",
                    job_type="fine-tune", name=args.base, config=config, dir=str(args.out))
    try:
        run = wandb.init(**tracking, settings=wandb.Settings(init_timeout=30))
    except wandb.errors.Error as exc:
        print(f"W&B connection failed, saving the run offline: {exc}", flush=True)
        run = wandb.init(**tracking, mode="offline")
    with run:
        run.define_metric("epoch")
        run.define_metric("train/*", step_metric="epoch")
        run.define_metric("val/*", step_metric="epoch")
        train(args, run, config)
        torch.cuda.empty_cache()
        before = {}
        for phase, model in (("baseline", args.base), ("fine_tuned", TRAINABLE[args.base])):
            output = args.out / f"{phase}.json"
            dtype = "bfloat16" if args.base == "dinov3_b" else "float16"
            subprocess.run([sys.executable, str(HERE / "reproduce.py"), "--model", model,
                            "--crops", str(args.crops), "--device", "cuda", "--dtype", dtype,
                            "--batch-size", "32", "--weights", str(args.out / "weights"),
                            "--cache", str(args.out / "embeddings"), "--out", str(output)], check=True)
            for method, result in json.loads(output.read_text())["methods"].items():
                run.summary[f"{phase}/{method}/params"] = result["params"]
                for split, scores in result["observed"].items():
                    run.summary.update({f"{phase}/{split}/{method}/{key}": value for key, value in scores.items()})
                    if phase == "baseline":
                        before[split, method] = scores
                    else:
                        run.summary.update({f"delta/{split}/{method}/{key}": value - before[split, method][key]
                                            for key, value in scores.items()})


if __name__ == "__main__":
    main()
