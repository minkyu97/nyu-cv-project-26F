#!/usr/bin/env bash
# Recreate the research environment shared by experiments/ and poc-sam/ (environment.yml, identical in both):
#   conda/mamba env at ../envs/research-py312 -> local sam3 patch -> .venv and .env312 links -> checks
set -euo pipefail
cd "$(dirname "$0")"
ENV=../envs/research-py312
CONDA=$(command -v mamba || command -v conda || echo "$HOME/miniforge3/condabin/mamba")
[ -x "$ENV/bin/python" ] || "$CONDA" env create -y -p "$ENV" -f environment.yml
SITE=$("$ENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
# start_session must not pass offload_state_to_cpu to SAM3.1 (sam3 commit f1647e8); applied once
grep -q 'hasattr(self, "offload_state_to_cpu")' "$SITE/sam3/model/sam3_base_predictor.py" || \
  patch -p1 -d "$SITE" < patches/sam3_offload_state_to_cpu.patch
ln -sfn "$ENV" .venv      # model / GPU scripts:   .venv/bin/python ...
ln -sfn "$ENV" .env312    # evaluation scripts:    .env312/bin/python ...  (the same environment)
.venv/bin/python -I elision_check.py
.venv/bin/python -c "
import numpy, torch, sam3, ultralytics, transformers, cv2, motmetrics
b = numpy.show_config(mode='dicts')['Build Dependencies']['blas']
print('numpy', numpy.__version__, 'BLAS', b.get('name'), '| torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      '| ultralytics', ultralytics.__version__, '| transformers', transformers.__version__, '| opencv', cv2.__version__)"
