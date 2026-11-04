# experiments: implementation-direction experiments and report

Code and results of the experiments comparing detection, tracking, Re-ID, time priors and overall architectures. Conclusions and rationale are in **`REPORT.md`** (HTML: `results/REPORT.html`). SAM experiments are in `../poc-sam/`; the web demo of the recommended architecture is in `../poc-v2/`.

---

## 1. Environment
```bash
cd experiments
./setup_env.sh      # environment.yml → ../envs/research-py312 (shared with poc-sam/), sam3 patch, .venv·.env312 links, checks
```
- Stack: Python 3.12 + NumPy 1.26.4 + torch 2.10 cu128 + the same versions as in the experiments: ultralytics 8.4.199, transformers 5.22.1, timm 1.0.30, faiss-cpu 1.15.1, ...
- `.venv/bin/python` (GPU / models) and `.env312/bin/python` (CPU evaluation) in scripts and docs point to the same environment.
- The Python 3.14 + NumPy 1.26.4 environment used at the time of the experiments has the elision bug and was replaced; how to rebuild it is in `env-legacy-py314.md`. After the replacement the Re-ID evaluation reproduced all 121 metrics.

---

## 2. Files
| Group | Files | Report section |
|---|---|---|
| Report | `REPORT.md`, `build_report_html.py` (→ `results/REPORT.html`), `numpy-bug.md`, `position-cues.md` | all |
| Single-camera tracking | `exp2_yolo_bytetrack.py` | §4 |
| GT-tracklet Re-ID | `exp4a_extract_crops.py`, `exp4b_embed.py`, `exp4c_eval_reid.py`, `exp4d_adapt.py`, `reid_models.py`, `fig_retrieval.py` | §5 |
| Full pipeline | `exp5a_filter_map.py`, `exp5b_pipeline_eval.py`, `exp5c_mtmc_cluster.py`, `exp5d_route_eval.py` | §6 |
| Alternatives | `alt1_detect_cache.py` (detectors), `alt2_track_offline.py`·`alt2b_tracker_speed.py` (trackers), `alt3_reid_finetune.py` (fine-tuning), `alt4_matching.py`·`alt4_seg_crops.py`·`rerank.py` (aggregation, re-ranking, time priors), `alt5_e2e_gallery.py` (architectures), `alt6_index_bench.py` (index), `alt7_position_cues.py` (in-camera position cues for route linking, `position-cues.md`) | §9.3, §9.4 |
| Runnable architectures | `arch_lib.py`, `arch_a_tracklet_search.py`, `arch_b_detection_search.py`, `arch_c_cluster_search.py` (Architecture D is in `../poc-sam/`) | §9.6 |
| Run queues and measurement | `alt_run_*.sh`, `rerun_unthrottled.sh`, `rerun_part2.sh`, `run_after_yolo.sh`, `bench_matmul.py`, `bench_summary.py`, `gpu_watch.sh`, `throttle_watch*.sh`, `run_safe.sh` | §1.4, §2.1 |
| NumPy bug | `elision_repro.py`, `elision_check.py` | `numpy-bug.md` |
| Shared | `common.py` (dataset paths, synchronized time, evaluation functions) | – |

| Directory | Contents |
|---|---|
| `cache/` | GT / predicted crops and embeddings (`crops_gt`, `crops_pred`, `crops_e2e_*`, `crops_gt_seg`, `crops_bench`); sighting indexes of the demo pipeline for `alt7` (`sighting_index/`: S04_full built for it, S02_full and S05_1000 hard links to `../poc-v2/index`) |
| `results/` | Result JSON, tracks (`exp2_tracks`, `alt/`), figures (`figures/`), runnable-architecture outputs (`arch_demo/`) |
| `weights/` | YOLO26x/l/m, YOLO11x, RT-DETR-x, YOLO26x-seg, fine-tuned Re-ID (`ft_siglip2b_s134`, `ft_clipreid_s134`, `ft_dinov3b_s134`) |
| `logs/` | Run logs and GPU / RAM records |
| `trackers/` | BoT-SORT + Re-ID config (`botsort_reid.yaml`) |
| `patches/` | sam3 fix (applied by `setup_env.sh`) |

Reproduction commands are in `REPORT.md` §8.
