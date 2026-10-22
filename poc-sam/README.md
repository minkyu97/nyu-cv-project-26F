# poc-sam: SAM3 / SAM3.1 evaluation

Related sections: `../experiments/REPORT.md` §2 (SAM3 vs SAM3.1 vs YOLO), §3 (chunking), §7.5 (where to use SAM), §9.4 (Architecture D)

Code and results of the tests on whether the SAM3 family can be used for vehicle detection and tracking. Conclusion: not in the main pipeline; only as an aid for text search and mask visualization (`REPORT.md` §7.5).

---

## 1. Environment
```bash
cd poc-sam
./setup_env.sh      # environment.yml → ../envs/research-py312 (shared with experiments/), sam3 patch, .venv·.env312 links, checks
```
- Stack: Python 3.12 + NumPy 1.26.4 (sam3 requires `numpy<2`) + torch 2.10 cu128 + sam3 (commit `f1647e8`)
- `patches/sam3_offload_state_to_cpu.patch`: keeps `start_session` from passing the unsupported `offload_state_to_cpu` argument to SAM3.1. `setup_env.sh` applies it once.
- sam3 imports `pkg_resources`, so setuptools is pinned to 81.0.0.
- GPU memory: SAM3.1 (32 objects) needs about 10–20 GiB; SAM3 (3.0) reaches 20 GiB at about 115 frames. Wrap heavy jobs with `run_safe.sh` (RAM cap).
- SAM weights are downloaded automatically from Hugging Face `facebook/sam3` and `facebook/sam3.1` (access approval required).

---

## 2. Files
| File | Contents |
|---|---|
| `sam_video_prompt.py` | **Text-prompt test** (formerly `sam_test.ipynb`). Video clip → JPEG frame folder → SAM3.1 session → prompt → propagation → detections JSON + video with boxes |
| `exp1_sam_clip.py`, `exp1_compare.py` | Experiment 1: SAM3 / SAM3.1 / YOLO26x + ByteTrack on the same clip (§2) |
| `exp3_run_chunks.sh`, `exp3_stitch.py` | Experiment 3: 300-frame chunks + 30-frame overlap + IoU stitching (§3) |
| `arch_d_sam3_search.py` | Architecture D: tracklet gallery search built on SAM3.1 (§9.4, §9.6) |
| `common.py`, `arch_lib.py`, `reid_models.py`, `rerank.py` | Shared modules (copies of `../experiments/`) |
| `run_safe.sh`, `gpu_watch.sh`, `elision_check.py` | RAM-capped runner, GPU state logger, NumPy bug check |
| `weights/ft_siglip2b_s134.pt` | Re-ID model of Architecture D (hard link to experiments) |
| `results/` | Results of experiments 1 and 3 (`exp1_*`, `exp3_*`) and Architecture D (`arch_demo/arch_d_*`). `exp2_tracks/*/S02_c009.npy` are the YOLO baseline tracks (hard links) |
| `cache/frames/` | SAM input frame folders (`<scenario>_<camera>_<start>_<length>`). `S06_c041_1_300` was created by the notebook |
| `outputs/` | Results of `sam_video_prompt.py`. `S06_c041_red_car_notebook.mp4` is the notebook's result |
| `logs/` | Run logs |

---

## 3. Running the tests again
```bash
# text-prompt test (dataset camera or any video)
./run_safe.sh 20G logs/sam_prompt.log .venv/bin/python sam_video_prompt.py --scen S06 --cam c041 --prompt "red car" --frames 300
.venv/bin/python sam_video_prompt.py --video /path/to/clip.mp4 --prompt "white truck" --frames 150
#   --version sam3 (3.0, up to about 110 frames), --max-obj 32, --batch 2, --start, --gpu-fraction

# experiment 1: SAM3.1 (32 objects, batch 2) → comparison with YOLO
./run_safe.sh 18G logs/x.log .venv/bin/python exp1_sam_clip.py --version sam3.1 --scen S02 --cam c009 --max-obj 32 --batch 2
.env312/bin/python exp1_compare.py --scen S02 --cam c009 --ranges 1-90 1-300

# experiment 3: chunking + stitching
GPU_FRACTION=0.85 ./exp3_run_chunks.sh S02 c009 300 30 1110 && .env312/bin/python exp3_stitch.py --bytetrack results/exp2_tracks/yolo26x_640_bytetrack

# Architecture D (the query photo is a GT crop from experiments)
.venv/bin/python arch_d_sam3_search.py --scen S05 --cams c018 c020 --max-frames 150 \
    --query ../experiments/cache/crops_gt/S05/c019/c019_332_308.jpg --out results/arch_demo
```

**Check (new environment):** `sam_video_prompt.py --scen S06 --cam c041 --prompt "red car" --frames 300`
- Detections in all 300 frames; 6 objects tracked
- Propagation 1.82 fps, peak VRAM 10.2 GiB, model loading 28 s
- OpenCV installed with pip has no H.264 encoder, so the video is saved as MPEG-4 (`mp4v`); it plays in VLC and most players.

---

## 4. Changes from the notebook (`sam_test.ipynb`)
| Item | Notebook | `sam_video_prompt.py` |
|---|---|---|
| Input | S06 c041 only, 300 frames | `--scen/--cam` or `--video`, `--start`, `--frames` |
| Object limit | default 16 (misses new vehicles, §2) | 32, batch 2 |
| Boxes | SAM default boxes (can grow with stray pixels) | largest connected component of each mask |
| Memory | no limit | VRAM cap, RAM cap via `run_safe.sh` |
| Output | mp4 only | detections JSON (with summary) + mp4, frame folder cache reused |
