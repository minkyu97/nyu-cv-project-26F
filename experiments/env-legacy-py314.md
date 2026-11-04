# Record: execution environment at the time of the experiments (legacy)

The GPU jobs of the experiments in `REPORT.md` §2–§9 ran in the environment below. It combines Python 3.14 with NumPy 1.26.4 (a source build without BLAS) and therefore has the temporary-elision bug (`numpy-bug.md`). The current `.venv` was replaced by the Python 3.12 environment built from `environment.yml` (`../envs/research-py312`). After the replacement the Re-ID evaluation (`exp4c`) reproduced all 121 metrics, and the Architecture A run returned the same top-10 ranks and times with score differences of at most 0.0007 (decoding differences from OpenCV 5.0 → 4.11).

Rebuild this environment only when exactly the same environment is needed:

1. Base: the user conda environment `nyu-cv` (`~/miniforge3/envs/nyu-cv`)
   - Python 3.14.7 (conda-forge), torch 2.10.0+cu128 / torchvision 0.25.0+cu128 (pip), numpy 1.26.4 (pip source build), opencv 5.0.0 (conda-forge)
   - scipy 1.17.1, timm 1.0.30, einops 0.8.2, iopath 0.1.10, pycocotools 2.0.11, setuptools 81.0.0
   - sam3 0.1.0 = `git+https://github.com/facebookresearch/sam3.git@f1647e8d0c1d280991f4d1b7d974c2704537fe66` + `patches/sam3_offload_state_to_cpu.patch`
2. A venv on top of it with the additional packages:
   ```bash
   ~/miniforge3/envs/nyu-cv/bin/python -m venv --system-site-packages ../envs/legacy-py314-exp
   ../envs/legacy-py314-exp/bin/pip install faiss-cpu==1.15.1 lap==0.5.13 motmetrics==1.4.0 onnxruntime-gpu==1.31.1 \
       pandas==2.3.3 polars==2.1.0 transformers==5.22.1 tokenizers==0.23.3 ultralytics==8.4.199
   ```
3. The environment used for CPU evaluation was created with `mamba create -p ../envs/legacy-py312-eval python=3.12 numpy=1.26 scipy pandas opencv psutil` followed by `pip install motmetrics`.
