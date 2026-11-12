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

The comparison uses 450 S02 and 1,779 S05 tracklets, with 21,357 crops total. All values below are S05 mAP.

| Model | Cosine | Selected post-processing | mAP |
| --- | ---: | --- | ---: |
| Public SigLIP2-B, MPS | 40.87% | Mean-centering | 42.09% |
| Public CLIP-ReID, MPS | 32.13% | k-reciprocal | 34.92% |
| Public SigLIP2-ReID, L40S ONNX | 67.48% | k-reciprocal | 70.42% |
| Public SigLIP2-ReID, MPS PyTorch | 67.60% | k-reciprocal | 70.36% |

[SigLIP2-B](results/extended-siglip2-base.json) · [CLIP-ReID](results/clip-reid.json) · [SigLIP2-ReID ONNX](results/siglip2-reid-l40s.json) · [SigLIP2-ReID PyTorch](results/siglip2-reid-mps.json)

The older SigLIP2-B embedding archive yielded 40.52% cosine mAP. The later full run yielded 40.87%. The cause of the original embedding difference is unresolved. The evaluator agrees with the original C5 code on identical embeddings. [Older SigLIP2-B results](results/siglip2-base.json)

Historical NaFlex, DINOv2, alternative matching and fusion results are retained. Their runnable code and timing experiments are in commits `e2f84ba` and `a39515e`. [NaFlex](results/siglip2-base-naflex-mps.json) · [DINOv2](results/dinov2-small-mps.json) · [Fusion](results/fusion-with-reid.json)
