#!/bin/bash
#SBATCH --job-name=cv-candidate
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --array=0-6%2
set -euo pipefail
run=$1
root=$2
models=(yolo26x-o2o rtdetrv2-r18 dfine-m deimv2-native-s ecdet-s ecdet-m rtdetrv4-m)
shift 2
if [[ $# -gt 0 ]]; then models=("$@"); fi
model=${models[$SLURM_ARRAY_TASK_ID]}
export HF_HOME="$root/hf-cache" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=False
export PYTHONPATH="$run/overlay:$root/shortlist-20261112T222015Z/headless"
cd "$run/code"
"$root/detector/.venv/bin/python" candidate_benchmark.py --model "$model" --dataset "$root/data" --upstream "$run/upstream" --weights "$run/weights" --out "$run/smoke-cuda/$model" --scope smoke --device cuda --dtype float16
"$root/detector/.venv/bin/python" candidate_benchmark.py --model "$model" --dataset "$root/data" --upstream "$run/upstream" --weights "$run/weights" --out "$run/results/$model" --scope full --device cuda --dtype float16
