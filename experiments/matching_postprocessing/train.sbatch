#!/usr/bin/env bash
#SBATCH --job-name=cv-match
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077

code="$1"
train_crops="$2"
eval_crops="$3"
out="$4"
model="$5"
shift 5

crops=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/cv-match.XXXXXX")
trap 'rm -rf -- "$crops"' EXIT
mkdir -p "$out"
for archive in "$train_crops" "$eval_crops"; do
  tar --warning=no-unknown-keyword --exclude='._*' --exclude='*/._*' -xf "$archive" -C "$crops"
done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$code/.venv/bin/python" "$code/train.py" --base "$model" --crops "$crops" --out "$out" "$@"
