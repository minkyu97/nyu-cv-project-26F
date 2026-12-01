# Matching post-processing (§9.3.5)

**[Read the results](results/README.md)** — one comparison page for training, matching methods and diagnostic controls.

This experiment searches CityFlowV2 ground-truth vehicle tracklets. It contains our matching work; detection and tracking are separate experiments.

## Code map

| File | Purpose |
| --- | --- |
| `extract_crops.py` | Build indexed vehicle crops from CityFlow GT boxes. |
| `embed.py` | Load the pinned public/fine-tuned checkpoints and encode crops. |
| `evaluate.py` | C5 matching methods, shared ranking metrics and diagnostic helpers. |
| `reproduce.py` / `run.sh` | Reproduce the original C5 comparison from crops. |
| `train.py` / `train.sbatch` | Fine-tune one backbone on a CUDA GPU. |
| `analyze_matching.py` | Pack frozen features and audit the original C5 neighbors. |
| `research_matching.py` | Select additional methods on S02, evaluate S05, optionally log a completed run. |
| `report_results.py` | Generate the single results page from the preserved JSON records. |
| `test_*.py` | Numerical parity, graph behavior and run-integrity checks. |

## Original C5 reproduction

The original methods are Cosine, global mean-centering, alpha query expansion, DBA and k-reciprocal. [Original C5 report](https://github.com/minkyu97/nyu-cv-project-26F/blob/f38b08f1c3fde08a8684129b99eee6343d97b733/experiments/REPORT.md)

```bash
cd experiments/matching_postprocessing
uv sync --locked --extra tracking
./run.sh crops
PYTORCH_ENABLE_MPS_FALLBACK=1 ./run.sh --model siglip2_b --device mps
```

Set `CITYFLOW_DATASET` for a different dataset root; pass `--crops /path/to/crops` to reuse crops. Use `--model clipreid_pt_c05` for the original CLIP-ReID adapter. For the public SigLIP2-ReID checkpoint, use `--model siglip2_reid_torch` on MPS, or `./run.sh onnx --device cuda` for ONNX. Optional team checkpoints go in `cache/weights/` and are selected by their `ft_*` model name.

## Frozen-embedding matching comparisons

Frozen packs, crops and trained weights are **not in Git**. If packs already exist, pass their directory with `--packs`. The original NYU Torch copy is at `/scratch/wk2376/cv-matching-analysis-20261119/packs`; this private path is optional, not a portable prerequisite.

To rebuild the inputs from the dataset, generate the training/evaluation crops and fine-tune all four backbones. Training requires a suitable CUDA GPU.

```bash
./run.sh crops --scen S01 S03 S04 S02 S05 --out cache/crops_train_eval
for backbone in siglip2_b siglip2_b_384 clipreid_pt_c05 dinov3_b; do
  uv run --locked --extra tracking python train.py \
    --base "$backbone" --crops cache/crops_train_eval --out "cache/finetune/$backbone"
done
uv run --locked --extra tracking python analyze_matching.py \
  --prepare cache/finetune --indices cache/crops_train_eval --packs cache/packs
```

Run the matching comparison on the resulting packs:

```bash
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  uv run --locked --extra tracking python research_matching.py --packs cache/packs
```

The runner prints a fresh `cache/runs/matching-<UTC time>` output directory. An explicit `--out` must be new or empty. All S02 settings are written before S05 is opened; `summary.json` is written only after every requested backbone finishes. Numerical reruns produce JSON. Published case images and run notes are preserved review snapshots.

Upload a completed, previously unlogged run when needed:

```bash
WANDB_ENTITY=wk2376-new-york-university WANDB_PROJECT=nyu-cv-project-26f \
  uv run --locked --extra tracking python research_matching.py \
  --out /path/to/completed-run --log-only
```

## Validation and report generation

```bash
uv run --locked --extra tracking python -m unittest test_research_matching -v
uv run --locked --extra tracking python report_results.py --check
```

Regenerate `results/README.md` with `uv run --locked --extra tracking python report_results.py`. Its tables read the saved JSON and verify that merged C5/new-method rows share the same frozen inputs and reference scores.

The optional official Cheb-GR parity test uses `cache/research-20261130/Fast-GCR` at commit `a3f67722b7c87fe3c4f1e0b80055b9487875a3ad`. The checkpoint-format test requires the actual crops and ONNX extra:

```bash
CITYFLOW_REID_CROPS=cache/crops_gt PYTORCH_ENABLE_MPS_FALLBACK=1 \
  uv run --locked --extra onnx python -m unittest test_reid_formats -v
```

The fine-tuning recipe uses S01/S03/S04, 15 epochs of 120 steps, 16 IDs × 4 crops per batch, the last four transformer blocks, and ID plus triplet loss. S02 selects the checkpoint and matching settings; S05 reports the held-out results. `train.sbatch` takes the experiment directory, training crop archive, evaluation crop archive, output directory and backbone name. Include scene directories and `index_<scene>.json` at each archive root.
