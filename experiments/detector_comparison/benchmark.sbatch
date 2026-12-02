#!/bin/bash
#SBATCH --job-name=cv-detector
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --array=0-9%2
set -euo pipefail

# Submit from the experiment directory. Paths and optional overlays are explicit.
if [[ $# -ne 4 ]]; then
  echo "Usage: sbatch benchmark.sbatch DATASET UPSTREAM WEIGHTS OUTPUT" >&2
  exit 2
fi
dataset=$1
upstream=$2
weights=$3
out=$4
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python_bin=${PYTHON_BIN:-$PWD/.venv/bin/python}
models=(yolo26x rtdetrv2-r50 dfine-x yolo26x-o2o rtdetrv2-r18 dfine-m deimv2-native-s ecdet-s ecdet-m rtdetrv4-m)
model=${models[${SLURM_ARRAY_TASK_ID:?Missing array task index}]}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=False
# The caller may set HF_HOME or HF_HUB_OFFLINE when checkpoints are already staged.
if [[ -n ${NATIVE_OVERLAY:-} ]]; then export PYTHONPATH="$NATIVE_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"; fi
if [[ -n ${HEADLESS_OVERLAY:-} ]]; then export PYTHONPATH="$HEADLESS_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"; fi

for scope in smoke full; do
  "$python_bin" benchmark.py --model "$model" --dataset "$dataset" \
    --upstream "$upstream" --weights "$weights" --out "$out/$scope/$model" \
    --scope "$scope" --device cuda --dtype float16
done
