#!/bin/bash
#SBATCH --job-name=cv-full-scenes
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%4
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: sbatch full_validation.sbatch DATASET UPSTREAM WEIGHTS OUTPUT" >&2
  exit 2
fi
dataset=$1
upstream=$2
weights=$3
out=$4
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python_bin=${PYTHON_BIN:-$PWD/.venv/bin/python}
models=(rtdetrv2-r50 dfine-x rtdetrv4-m ecdet-s)
model=${models[${SLURM_ARRAY_TASK_ID:?Missing array task index}]}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=False
if [[ -n ${NATIVE_OVERLAY:-} ]]; then export PYTHONPATH="$NATIVE_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"; fi
if [[ -n ${HEADLESS_OVERLAY:-} ]]; then export PYTHONPATH="$HEADLESS_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"; fi

for scope in smoke full-validation; do
  "$python_bin" benchmark.py --model "$model" --dataset "$dataset" \
    --upstream "$upstream" --weights "$weights" --out "$out/$scope/$model" \
    --scope "$scope" --device cuda --dtype float16
done
