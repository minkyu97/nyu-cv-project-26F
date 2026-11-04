# NumPy temporary elision bug report (Python 3.14 + NumPy 1.26.4)

Related section: `REPORT.md` §1.3 · Reproduction scripts: `experiments/elision_repro.py` (minimal reproduction), `experiments/elision_check.py` (per-operator check)

---

## 1. Summary

| Question | Conclusion |
|---|---|
| Is this a known issue? | **Yes, it is a known issue.** Reported as NumPy [#28681](https://github.com/numpy/numpy/issues/28681) (reported 2025-04-10, "temporary elision heuristics are broken on Python 3.14") and fixed by [#28748](https://github.com/numpy/numpy/pull/28748) (merged 2025-04-22). The fix is **included from NumPy 2.3.0 onward**. Because of this problem, CPython also added a replacement C API in 3.14 (`PyUnstable_Object_IsUniqueReferencedTemporary`, [gh-133164](https://github.com/python/cpython/issues/133164)). |
| Why is there no problem on 3.12? | The problem was not "fixed" in 3.12; it is **new in 3.14**. The `LOAD_FAST_BORROW` optimization in 3.14 makes the reference count of an array held in a local variable appear as 1, and NumPy 1.26 mistakes it for a "disposable temporary array". In 3.12 and 3.13, `LOAD_FAST` takes an extra reference (reference count 2 or more), so named variables never become reuse candidates. |
| Does upgrading to NumPy 2.x fix it on 3.14? | **Yes, with NumPy 2.3.0 or later.** Not every 2.x release is fixed, however: on 3.14, 2.2.6 still corrupts 4 of the 6 operations. 2.3.0, 2.3.2 and 2.5.4 are all OK, and reuse of genuine temporary arrays (the performance optimization) is preserved. |
| Can NumPy 2.x be used if SAM is dropped? | **Yes.** In the current environment, `sam3` is the only package that requires `numpy<2`. In a separate Python 3.14 + NumPy 2.5.4 environment, all project packages import and the §9 scripts re-run correctly (§6, §7). |
| Did it affect project results? | **No report metric was changed by the elision bug.** Some §9 experiments were computed in this environment, so all of them were re-verified. Every metric in `REPORT.md` was identical; only 25 IDP values not used in the report were wrong (max 0.016) and have been corrected. Separately, NumPy in the same environment was **built without BLAS**, which made matrix multiplication about 200× slower; this inflated the numpy search time in §9.3.7, which was re-measured (§7, §8). |

---

## 2. Symptoms and reproduction

Applying an operator to a large array (256 KiB or larger) created inside a function **overwrites the original array with the result**, silently changing its values without any error.

```python
def f(a, b):
    y = a.astype(bool)
    _ = (y & b).sum()   # y must not change
    return int(y.sum())
```

```text
$ ~/miniforge3/envs/nyu-cv/bin/python -I experiments/elision_repro.py      # Python 3.14.7 + NumPy 1.26.4
python 3.14.7 numpy 1.26.4 n=  3000000: y.sum() = 10      (expected 300000)
$ experiments/.env312/bin/python -I experiments/elision_repro.py                   # Python 3.12.16 + NumPy 1.26.4
python 3.12.16 numpy 1.26.4 n=  3000000: y.sum() = 300000 (expected 300000)
```

The result of `y & b` is written in place of `y`, so the subsequent `y.sum()` returns the sum of `y & b` (10).

### 2.1 Check by version combination (`elision_check.py`)
For 6 operators (`m & b`, `x + 1.0`, `x * 2.0`, `-x`, `~m`, `x[~m]`), we checked whether an array created inside a function changed after the operation. `x[~m]` is the pattern reported in NumPy #28681. A small array (39 KiB) serves as the control. The last column is the peak memory usage of `((x*2)+1)+3` divided by the size of 1 array: 1 means reuse of genuine temporary arrays is active, and 2 means it is disabled.

| Python | NumPy | Local-variable load instruction | 39 KiB array | 11.7 MB array | Temporary reuse (elision) |
|---|---|---|---|---|---|
| 3.12.16 | 1.26.4 | `LOAD_FAST` | OK | OK | 1.00 (active) |
| 3.13.18 | 1.26.4 | `LOAD_FAST` | OK | OK | 1.00 |
| 3.13.18 | 2.2.6 | `LOAD_FAST` | OK | OK | 1.00 |
| **3.14.7** | **1.26.4** (current `nyu-cv`) | `LOAD_FAST_BORROW` | OK | **all 6 corrupted** | 1.00 |
| **3.14.7** | **2.2.6** | `LOAD_FAST_BORROW` | OK | **4 corrupted** (`m & b`, `-x`, `~m`, `x[~m]`) | 1.00 |
| 3.14.7 | 2.3.0 | `LOAD_FAST_BORROW` | OK | OK | 1.00 |
| 3.14.7 | 2.3.2 | `LOAD_FAST_BORROW` | OK | OK | 1.00 |
| 3.14.7 | 2.5.4 | `LOAD_FAST_BORROW` | OK | OK | 1.00 |

- On 3.13 and earlier, even pre-fix NumPy (1.26.4, 2.2.6) is OK. The problem occurs only when Python 3.14 is combined with a pre-fix NumPy.
- On 3.14 + 2.2.6, `x + 1.0` and `x * 2.0` did not reproduce, but the other 4 were corrupted. The condition is therefore "NumPy 2.3.0 or later", not "NumPy 2.x".
- In the fixed versions, the temporary reuse metric also stays at 1.00. The fix did not disable the optimization; it made the decision criterion accurate.
- Test environment: temporary venvs separate from the project environment. Python 3.13 from conda-forge; NumPy 2.3.2, 2.5.4 and 2.2.6 (3.13) as PyPI wheels; 1.26.4 (3.13), 2.2.6 (3.14) and 2.3.0 (3.14) as pip source builds.

---

## 3. Cause

### 3.1 NumPy temporary elision
When operations are chained, as in `a + b + c`, the intermediate result (`a + b`) is a temporary array that is discarded immediately. Instead of allocating a new array, NumPy **reuses such a temporary array in place to hold the result of the next operation**, saving memory and time. This optimization is called temporary elision.

According to the NumPy 1.26.4 source (`numpy/core/src/multiarray/temp_elide.c`), the conditions for applying it are as follows.
- **Reference count of 1** (`Py_REFCNT == 1`). This is the basis for judging that the array is a temporary not referenced anywhere else.
- Exactly of type `ndarray`, with a numeric dtype, **owning its data** (views excluded), and writable.
- Size **256 KiB or larger** (`NPY_MIN_ELIDE_BYTES`). Small arrays are excluded because the gain is small.
- The other operand has the same shape or is a scalar, and the result can be stored safely in the same dtype.
- The C call stack, inspected with `backtrace()`, shows that the call came directly from the Python interpreter (`_PyEval_EvalFrameDefault`). This filters out calls made directly by C extensions through the C API; on platforms without `backtrace`, elision is disabled entirely.
- For commutative operations (`+`, `*`, `&`, etc.), if the left operand does not qualify, **the right operand is also checked as a reuse candidate**.

### 3.2 Change in CPython 3.14 (`LOAD_FAST_BORROW`)
- Up to 3.13, pushing a local variable onto the evaluation stack (`LOAD_FAST`) incremented its reference count by 1. While `y & b` was being computed, the reference count of `y` was therefore at least 2 (local variable + stack).
- As a performance optimization, 3.14 replaced some `LOAD_FAST` instructions with **`LOAD_FAST_BORROW`, which does not increment the reference count** (CPython gh-130704). An array created inside a function now has a reference count of 1 even during an operation.
- NumPy 1.26 mistakes this array for a "temporary array about to be discarded" and writes the result in place. The local variable `y` still points to that array, so the original is overwritten.
- Comparing the bytecode of the same function shows the difference directly (`elision_check.py` output).
  - Python 3.12: `LOAD_FAST`
  - Python 3.13: `LOAD_FAST`, `LOAD_FAST_LOAD_FAST`
  - Python 3.14: `LOAD_FAST_BORROW`, `LOAD_FAST_BORROW_LOAD_FAST_BORROW`

### 3.3 Why 3.12 has no problem
- The bug was not fixed in 3.12; 3.12 simply does not have `LOAD_FAST_BORROW`, which triggers the bug. Named local variables always have a reference count of 2 or more, so they are excluded from reuse, and only genuine temporary arrays are reused.
- NumPy 1.26 officially supports only Python 3.9–3.12. No distribution for 3.14 (wheel or conda-forge build) exists. On conda-forge, NumPy for 3.14 is available from 2.3.2.
- NumPy 1.26.4 in the current `nyu-cv` environment was **built directly from source** by pip (`conda list` channel `pypi`, WHEEL tag `cp314-cp314-linux_x86_64`). The NumPy 1.26.4 metadata has no upper bound on the Python version, so the unsupported combination was installed without a warning.

### 3.4 Summary of trigger conditions
The bug occurs only when **all** of the following conditions hold. This is why most code appears correct while specific computations are silently wrong.
1. Python 3.14 or later, NumPy earlier than 2.3.0
2. A platform that supports `backtrace()`, such as Linux
3. The operand is an array of 256 KiB or larger that owns its data (views and the `.numpy()` result of a torch tensor do not qualify)
4. The array is referenced by a single local variable only. Typical for arrays newly created inside a function; arrays passed in by the caller do not qualify because the caller still holds a reference
5. An operator subject to elision (`+ - * / & | ^`, unary `-`, `~`, etc.). For commutative operations, the right operand also qualifies
6. The code is inside a function (or a comprehension inside a function). Variables in module top-level code are globals, and the module dictionary holds an extra reference, so they do not qualify (confirmed in §7)

Typical risky patterns are as follows.
- `y = a.astype(bool)` followed by `y & b` — the original reproduction code
- `m = x > 0.5` followed by `x[~m]` — `~m` flips `m` (NumPy #28681)
- `centre = np.exp(...)` followed by `[(mk * centre).sum() for mk in masks]` — on the first iteration, `centre` is overwritten with `mk * centre`. The same pattern exists in this project's `alt4_seg_crops.py`, but it did not corrupt anything there because the code runs at module level (§7)

---

## 4. Known-issue status and fix history
| Date | Details |
|---|---|
| 2025-04-10 | NumPy [#28681](https://github.com/numpy/numpy/issues/28681) reported. Found in JAX CI. Includes reproduction code in which `~flagged` modifies `flagged` |
| 2025-04-22 | NumPy [#28748](https://github.com/numpy/numpy/pull/28748) ("ENH: Support Python 3.14") merged. Interim fix that uses CPython internal APIs to check "whether the reference count is 1 and the interpreter stack holds only one strong reference" |
| 2025-05 | CPython [gh-133164](https://github.com/python/cpython/issues/133164) added `PyUnstable_Object_IsUniqueReferencedTemporary()` (3.14). The 3.14 "What's New" points to this API as the replacement for reference-count-1 checks |
| Second half of 2025 | NumPy 2.3.0 (targets Python 3.11–3.13, includes the fix) → 2.3.2 (3.14rc1 wheels) → [2.3.3](https://numpy.org/devdocs/release/2.3.3-notes.html) (official Python 3.14 support) |

- NumPy 1.26.x does not support Python 3.14, so the fix was not backported. The only remedy is not to use this combination.
- That 2.3.0 includes the fix was confirmed directly by the tests above (§2.1).

---

## 5. Does NumPy 2.x fix it?
- **NumPy 2.3.0 or later fixes it on Python 3.14 as well** (§2.1). Taking official support and distributions into account, **2.3.3 or later** is recommended.
- NumPy 2.0–2.2 predate the fix and still have the bug on 3.14 (confirmed with 2.2.6). These versions also have no official wheels for 3.14.
- Reuse of genuine temporary arrays is preserved after the fix, so there is no performance loss.

---

## 6. Feasibility of switching to NumPy 2.x without SAM

### 6.1 Package constraints
We checked the metadata (`Requires-Dist`) of every package installed in `nyu-cv` and in the experiment `.venv`.
- Packages that require `numpy<2`: **only `sam3` (`numpy<2,>=1.26`)**
- scipy 1.17.1: `numpy<2.7,>=1.26.4` — compatible with 2.x
- ultralytics 8.4.199: has an exclusion for NumPy 2.0–2.3.4, but it applies only to macOS (`platform_system == "Darwin"`)

### 6.2 Runtime verification
Leaving the project environments untouched, we verified the following in a separate venv that references the `nyu-cv` and `.venv` packages as-is, with only NumPy overridden to 2.5.4.
- Imports OK: torch 2.10.0, torchvision 0.25.0, OpenCV 5.0.0, scipy 1.17.1, Pillow 12.3.0, pandas 2.3.3, motmetrics 1.4.0, lap 0.5.13, faiss 1.15.1, onnxruntime 1.31.1, timm 1.0.30, transformers 5.22.1, ultralytics 8.4.199
- Basic operations OK: `torch.from_numpy` + CUDA, `cv2.resize`, FAISS search, `scipy.optimize.linear_sum_assignment`
- §9 scripts re-run OK: YOLO26x detection (`alt1`), tracking and evaluation (`alt2`), YOLO26x-seg inference (`alt4_seg_crops`), Re-ID embeddings (`exp4b`), index benchmark (`alt6`), per-architecture run scripts (`arch_a/b/c`) (§7)
- `sam3` also imports, but this is outside its supported range according to its metadata, and SAM inference was not verified.

### 6.3 Recommended environment
| Option | Configuration | Assessment |
|---|---|---|
| A | Python 3.12 + NumPy 1.26.4 | Runs the full pipeline, including SAM, in a single environment. Safest option (recommended option in `REPORT.md` §1.3) |
| B | Python 3.14 + NumPy ≥ 2.3.3 | Usable if SAM is not used. Verified in this report. If SAM mask visualization is needed, run only that part in environment A |
| C | Python 3.14 + NumPy 1.26.4 (current `nyu-cv`) | **Do not use.** Computations are wrong without any error |

- The project's recommended architecture (§9.5) does not use SAM in the main pipeline, so B is also entirely viable. However, a single unified environment across team members is important, so we recommend choosing one option and pinning it in `requirements`.
- If B is chosen, set a lower bound of `numpy>=2.3.3`; if A is chosen, specify Python 3.12 in `python_requires`/the conda environment, so that combination C cannot reappear.

**Applied result (after project cleanup):**
- `experiments/` and `poc-sam/` use A: Python 3.12 + NumPy 1.26.4 (conda-forge, with BLAS), restored with `environment.yml` + `setup_env.sh`.
- `poc-v2/` has no SAM, so it uses Python 3.12 + NumPy 2.5.4 (conda-forge), restored with `environment.yml` + `setup_env.sh`.
- The Python 3.14 + NumPy 1.26.4 environment (C) used during the experiments was deleted; only the reconstruction steps remain in `env-legacy-py314.md`.
- After the switch, all 121 Re-ID evaluation (`exp4c`) metrics were identical, and the architecture A run produced the same ranking with score differences of 0.0007 or less.

---

## 7. Impact check on project experiments

The earlier check in §1.3 covered only §2–§6. Some §9 experiments had their metrics computed in the `.venv` of that time, in which ultralytics and FAISS were installed (Python 3.14 + NumPy 1.26.4, since replaced), so they were checked again. Re-verification was performed in a separate Python 3.14 + NumPy 2.5.4 environment or in the Python 3.12 environment.

| Task (`REPORT.md` location) | Original environment | Re-verification method | Result |
|---|---|---|---|
| All §2–§6 metrics | Recomputed on Python 3.12 | Existing cross-check (`REPORT.md` §1.3) | Only 1 S05 threshold metric affected (already corrected) |
| §9.3.1 and §9.3.2 detector × tracker grid (`alt2`) | 3.14 + 1.26.4 | Full re-run on 3.14 + 2.5.4 | No differences in the IDF1, ID switches and predicted IDs per GT track used in the report, out of 432 metrics. **24 IDP values wrong** (max 0.016, not used in the report) → replaced with the corrected version |
| §9.3.2 BoT-SORT + Re-ID online (`exp2`) | 3.14 + 1.26.4 | Saved tracks re-evaluated on 3.12 | IDF1 identical. Only the IDP of S05 c033 was wrong (0.8795 → 0.8885) → corrected |
| §9.3.1 detection results (`alt1`) | 3.14 + 1.26.4 | 200 frames of S02 c006 re-detected on 3.14 + 2.5.4 | 5,035 rows bit-identical |
| §9.3.3 fine-tuning epoch selection (`alt3`) | 3.14 + 1.26.4 | S02 mAP logged during training compared with the 3.12 recomputed value | Match (SigLIP2-B 0.913 vs 0.912, DINOv3-B 0.750 vs 0.750) |
| §9.3.3 Re-ID embeddings (`exp4b`) | 3.14 + 1.26.4 | S02 recomputed on 3.14 + 2.5.4 | Bit-identical for both models |
| §9.3.4 background-removed crops (`alt4_seg_crops`) | 3.14 + 1.26.4 | Regenerated on 3.14 + 2.5.4, then evaluated on 3.12 | All 21,357 crops identical, metrics identical |
| §9.3.7 index benchmark (`alt6`) | 3.14 + 1.26.4 | Re-measured on 3.14 + 2.5.4 with no other workload | recall@10 identical. **numpy search time overestimated by 25–70× because of the build without BLAS** → replaced with the re-measured values |
| §9.6 per-architecture run examples (`arch_a/b/c`) | 3.14 + 1.26.4 | Re-run from the gallery stage on 3.14 + 2.5.4 | Top-10 rankings and scores all identical |
| §9.3.5, §9.3.6, §9.4, DINOv3 evaluation (`alt4_matching`, `alt5`, `exp5b~d`) | 3.12 | – | Not affected |

- **Evidence that the IDP was wrong:** back-calculating IDP from the saved IDF1 (0.9359) and IDR (0.9886) gives 0.8885, exactly the 3.12 recomputed value. Only the saved IDP is mathematically inconsistent with the other two metrics, so this is a computation error, not a rounding difference. It appears to have occurred in a large-array operation inside motmetrics; the exact location was not identified.
- **Why the background-removed crops were not affected:** the mask selection code in `alt4_seg_crops.py` (`(mk * centre).sum()`) is exactly the risky pattern in §3.4; if the same code is placed inside a function, `centre` is overwritten on 3.14 + 1.26.4 and the wrong mask is selected (reproduced on a 240×320 crop). In the actual script, this code is at **module top level**, so `centre` was a global variable; the module dictionary holds an extra reference to globals, so there was no effect. In other words, the impact is hard to judge from reading the code alone, which is why this check was carried out by re-running and comparing.
- **Originals preserved:** the original files containing the wrong values are kept as `results/*_np126bug.json` and `results/alt6_index_bench_np126noblas.json`, and the files without the suffix were replaced with the corrected versions.
- **Additional result:** during re-verification, the background-removed crop performance of the recommended model (fine-tuned SigLIP2-B) was also measured. S02 / S05 mAP dropped from 0.936 / 0.685 to 0.902 / 0.633, consistent with the conclusion of `REPORT.md` §9.3.4 that background removal is not recommended.

---

## 8. Side finding: NumPy built without BLAS
NumPy 1.26.4 in `nyu-cv` was built from source by pip without finding an optimized BLAS, so it performs matrix multiplication with NumPy's built-in fallback implementation. Results are correct, but much slower.

| Environment | BLAS | 2000×2000 float32 matrix multiplication |
|---|---|---|
| Python 3.14 + NumPy 1.26.4 (`nyu-cv`, source build) | None (`name: auto`, not detected) | **6,086 ms** |
| Python 3.12 + NumPy 1.26.4 (`.env312`) | Present (conda-forge `blas` 3.9.0) | 29.5 ms |
| Python 3.14 + NumPy 2.5.4 (PyPI wheel) | Present (scipy-openblas 0.3.34) | 24.7 ms |

- About a 200× difference. Accuracy is unaffected, but speed measurements of CPU matrix operations are unreliable. In this project, the numpy search time in §9.3.7 was affected and was therefore re-measured.
- NumPy matrix operations in notebooks run in the `nyu-cv` environment (e.g., `sam_test.ipynb`) are slow for the same reason.
- The supported combinations (A and B in §6.3) use official distributions (wheels or conda-forge), so this problem disappears as well. After creating an environment, checking the BLAS entry in the output of `python -c "import numpy; numpy.show_config()"` is recommended.

---

## 9. Preventing recurrence
- **Pinned environment:** unify the team environment on either A or B from §6.3, with versions specified.
- **Environment check script:** after creating a new environment, run `python -I elision_check.py` (copies in experiments, poc-sam and poc-v2) and confirm that no "CORRUPTED" appears (takes under 1 s).
- **Runtime warning:** we recommend having the common module (`common.py`) print a warning when `sys.version_info >= (3, 14)` and NumPy is earlier than 2.3.
- **Single validated environment:** recomputing only the metrics in a safe environment is prone to omissions, as happened here (§7). Running every stage in the same validated environment is safer.
- **Caution with source builds:** if pip starts a source build without a wheel, the combination is most likely unsupported. This can be prevented with `pip install --only-binary=numpy`.

---

## References
- NumPy issue #28681, "BUG: temporary elision heuristics are broken on Python 3.14": https://github.com/numpy/numpy/issues/28681
- NumPy PR #28748, "ENH: Support Python 3.14": https://github.com/numpy/numpy/pull/28748
- CPython issue gh-133164, "Add a C API function to detect temporaries": https://github.com/python/cpython/issues/133164
- CPython commit f2379535 (`PyUnstable_Object_IsUniqueReferencedTemporary`): https://github.com/python/cpython/commit/f2379535
- NumPy 2.3.0 release notes: https://numpy.org/devdocs/release/2.3.0-notes.html
- NumPy 2.3.3 release notes: https://numpy.org/devdocs/release/2.3.3-notes.html
- NumPy 1.26.4 `temp_elide.c`: https://github.com/numpy/numpy/blob/v1.26.4/numpy/core/src/multiarray/temp_elide.c
