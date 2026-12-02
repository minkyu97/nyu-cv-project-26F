#!/usr/bin/env bash
#SBATCH --job-name=cv-det-shortlist
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077

# Pass a detector Python environment, the staged CityFlow directory and a fresh run directory.
python_bin="$1"
dataset="$2"
run="$3"
shift 3
models=("$@")
if [[ ${#models[@]} -eq 0 ]]; then
  models=(yolo26x yolo26m rfdetr-s rfdetr-m rfdetr-b deimv2-s rtdetrv2-r50 dfine-x)
fi
mkdir -p "$run"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
export YOLO_AUTOINSTALL=False YOLO_CONFIG_DIR="$run/yolo-config"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
failures=0
for model in "${models[@]}"; do
  # Historical baseline settings; the controlled benchmark selects NMS on S02.
  nms=0.60
  if [[ "$model" == rtdetrv2-r50 ]]; then nms=0.40; fi
  printf 'START %s %s\n' "$model" "$(date -u +%FT%TZ)"
  if "$python_bin" reproduce.py --dataset "$dataset" --models "$model" --device cuda \
    --dtype float16 --batch-size 8 --nms-iou "$nms" --cache "$run/cache" --out "$run/$model.json"; then
    printf 'DONE %s %s\n' "$model" "$(date -u +%FT%TZ)"
  else
    printf 'FAILED %s %s\n' "$model" "$(date -u +%FT%TZ)" >&2
    failures=$((failures + 1))
  fi
done
test "$failures" -eq 0
