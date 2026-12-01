# Matching post-processing (§9.3.5)

Run the original C5 grid on CityFlowV2 ground-truth tracklets. The original five methods are cosine, mean-centering, αQE, DBA and k-reciprocal re-ranking. [Original C5 report](https://github.com/minkyu97/nyu-cv-project-26F/blob/f38b08f1c3fde08a8684129b99eee6343d97b733/experiments/REPORT.md)

## Run

```bash
cd experiments/matching_postprocessing
uv sync --locked
./run.sh crops
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model siglip2_b --device mps
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model siglip2_reid_torch --device mps \
  --out cache/siglip2-reid-mps.json
```

Generate crops once. Set `CITYFLOW_DATASET` for a different dataset location or pass `--crops /absolute/path/to/crops` to reuse extracted crops. Use `--model clipreid_pt_c05` for the original public CLIP-ReID comparison. Run `./run.sh onnx --device cuda` for the original SigLIP2-ReID ONNX path or use `--device cpu` for ONNX on a Mac.

Team checkpoints `ft_siglip2b_s134.pt` and `ft_clipreid_s134.pt` are supported when available. Put the file in `cache/weights/` or use `--weights /absolute/path/to/weights`, then select it with `--model`.

## Fine-tuning

Use a CUDA GPU with BF16 support. Generate the train and evaluation crops together once.

```bash
uv sync --locked --extra tracking
./run.sh crops --scen S01 S03 S04 S02 S05 --out cache/crops_train_eval
WANDB_PROJECT=nyu-cv-project-26f WANDB_BASE_URL=https://api.wandb.ai \
  uv run --locked --extra tracking python train.py \
  --base siglip2_b --crops cache/crops_train_eval --out cache/ft-siglip2-b
```

Run with a fresh output directory for each candidate. `clipreid_pt_c05` reproduces the second original backbone. `siglip2_b_384` tests the larger-input SigLIP2-B checkpoint. `dinov3_b` uses the pinned timm port of DINOv3 ViT-B/16. The port differs from the Transformers adapter in the original report.

The training recipe uses S01/S03/S04, 15 epochs of 120 steps, batches of 16 vehicle IDs × 4 crops, the last four transformer blocks and the original ID plus triplet loss. Select the epoch with S02 mAP using uniform gallery pooling. `train.py` then runs the same C5 evaluation before and after fine-tuning, selecting each matching method's parameters on S02 and reporting the fixed settings on S05. W&B records the training loss, S02 mAP by epoch and the final S02/S05 metrics in the `matching` group. Set `WANDB_MODE=offline` to save W&B metrics locally for a later sync.

`train.sbatch` takes the experiment directory, a tar archive of the S01/S03/S04 crops, a tar archive of the S02/S05 crops, an output directory and a backbone name, in that order. Include the scene directories and `index_<scene>.json` files at the root of each archive. Run `uv sync --locked --extra tracking` in the experiment directory before submitting.

To verify the PyTorch and ONNX checkpoint outputs on the same crops, run the focused parity test.

```bash
CITYFLOW_REID_CROPS=cache/crops_gt PYTORCH_ENABLE_MPS_FALLBACK=1 \
  uv run --locked --extra onnx python -m unittest test_reid_formats -v
```

## Code and protocol

- [`extract_crops.py`](extract_crops.py) retains the S02/S05 crop and index format from `exp4a_extract_crops.py`.
- [`embed.py`](embed.py) retains the C5 checkpoint adapters from `reid_models.py` and the batch encoder from `exp4b_embed.py`. The PyTorch SigLIP2-ReID adapter also runs locally on MPS.
- [`evaluate.py`](evaluate.py) retains C5 from `alt4_matching.py` and `rerank.py`. Query with one crop, area-weight the gallery, exclude the query camera at scoring time and choose settings on S02 before scoring S05.
- [`reproduce.py`](reproduce.py) loads crops and invokes the encoder in the same process. The cache includes the crop contents, indexes, checkpoint and runtime settings. The output includes the available [original metrics](results/reference-metrics.json).

## Results

[November 30 matching experiments: results and reproduction](results/matching-literature-20261130/README.md)

[Matching findings and research shortlist](results/matching-research-20261130.md)

The comparison uses 450 S02 and 1,779 S05 tracklets, with 21,357 crops total. All values below are S05 mAP.

| Model | Cosine | Selected post-processing | mAP |
| --- | ---: | --- | ---: |
| Public SigLIP2-B, MPS | 40.87% | Mean-centering | 42.09% |
| Public CLIP-ReID, MPS | 32.13% | k-reciprocal | 34.92% |
| Public SigLIP2-ReID, L40S ONNX | 67.48% | k-reciprocal | 70.42% |
| Public SigLIP2-ReID, MPS PyTorch | 67.60% | k-reciprocal | 70.36% |

[SigLIP2-B](results/extended-siglip2-base.json) · [CLIP-ReID](results/clip-reid.json) · [SigLIP2-ReID ONNX](results/siglip2-reid-l40s.json) · [SigLIP2-ReID PyTorch](results/siglip2-reid-mps.json)

The older SigLIP2-B embedding archive yielded 40.52% cosine mAP. The later full run yielded 40.87%. The cause of the original embedding difference is unresolved. The evaluator agrees with the original C5 code on identical embeddings. [Older SigLIP2-B results](results/siglip2-base.json)

### Torch fine-tuning reproduction

[S05 matching comparison](results/s05-comparison.md)

| Backbone | S05 cosine mAP before | S05 cosine mAP after | S05 cosine Rank-1 before | S05 cosine Rank-1 after |
| --- | ---: | ---: | ---: | ---: |
| SigLIP2-B 384 | 45.18% | **71.46%** | 63.41% | **81.39%** |
| SigLIP2-B | 40.85% | 68.13% | 60.15% | 79.76% |
| DINOv3-B (timm) | 11.94% | 42.89% | 39.63% | 69.14% |
| CLIP-ReID | 32.13% | 41.33% | 56.83% | 65.99% |

All four runs used 7,665 training crops from 184 identities and identical S02/S05 evaluation crops before and after training. The best S02 epochs were 13 for SigLIP2-B 384, 11 for SigLIP2-B, 15 for DINOv3-B and 12 for CLIP-ReID. The DINOv3-B run used the timm checkpoint's average pooling and 256-pixel input with BF16 evaluation. The other three runs evaluated in FP16.

DBA ranked first on S02 for fine-tuned SigLIP2-B 384. On S05 it scored 74.01% mAP and 80.83% Rank-1. Fine-tuned SigLIP2-B 384 encoded 174 S05 crops/s versus 390 crops/s for SigLIP2-B 256, measured in separate L40S jobs at batch size 32. [All 20 model–method comparisons](results/finetune-l40s/s05-comparison.json) · [W&B comparison](https://forge.coreweave.com/wandb/wk2376-new-york-university/nyu-cv-project-26f/runs/ygvxts52)

Historical NaFlex, DINOv2, alternative matching and fusion results are retained. Their runnable code and timing experiments are in commits `e2f84ba` and `a39515e`. [NaFlex](results/siglip2-base-naflex-mps.json) · [DINOv2](results/dinov2-small-mps.json) · [Fusion](results/fusion-with-reid.json)
