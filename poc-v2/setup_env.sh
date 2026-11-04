#!/usr/bin/env bash
# Recreate the demo environment from environment.yml (same tool as experiments/ and poc-sam/):
#   conda/mamba env at ../envs/demo-py312 -> .venv link -> checks
set -euo pipefail
cd "$(dirname "$0")"
ENV=../envs/demo-py312
CONDA=$(command -v mamba || command -v conda || echo "$HOME/miniforge3/condabin/mamba")
[ -x "$ENV/bin/python" ] || "$CONDA" env create -y -p "$ENV" -f environment.yml
if [ -e .venv ] && [ ! -L .venv ]; then
  echo "poc-v2/.venv is a real directory (an old venv); remove it, then run this script again" >&2
  exit 1
fi
ln -sfn "$ENV" .venv      # all commands use .venv/bin/python
.venv/bin/python -I elision_check.py
.venv/bin/python -c "
import numpy, torch, gradio, ultralytics, transformers, cv2
b = numpy.show_config(mode='dicts')['Build Dependencies']['blas']
print('numpy', numpy.__version__, 'BLAS', b.get('name'), '| torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      '| gradio', gradio.__version__, '| ultralytics', ultralytics.__version__, '| transformers', transformers.__version__, '| opencv', cv2.__version__)"
.venv/bin/ffmpeg -hide_banner -encoders 2>/dev/null | grep -q " libx264 " && echo "ffmpeg libx264: ok (route video in H.264)" \
  || echo "ffmpeg with libx264 not found: route videos fall back to VP8 WebM (slower)"
