#!/usr/bin/env bash
# run_full.sh — full-length tracker comparison on every camera of CityFlowV2 S01–S05.
#
# Default (variant A, results/full/):
#   1. detect.py  (YOLO26x, CUDA float32, batch 1) over the whole video  -> cache/full/dets/yolo26x/<S>_<cam>.{npy,json}
#   2. track.py   (5 trackers, CPU) over frames 1..frames_processed       -> results/full/<S>/<cam>_results.json
#   3. a run_info block (device, GPU, torch, git commit, ...) added to every result file
#
# Resumable: a camera whose detection cache is complete is not re-detected, and a result file that
# already holds all 5 trackers for the full length plus run_info is skipped.
# Safety: it writes only under results/full/ and cache/full/, never passes --save-tracks (which would
# write to cache/tracks/), and checks at exit that every other file under results/ is byte-identical.
#
# Requires track.py with S01/S03/S04 in SCENES (added with this script), committed before the run,
# so the recorded commit describes the code that ran.
#
# Variants on precomputed detection caches (no detection; tracking only, CPU):
#   bash run_full.sh --dets-dir cache/full/dets_nms040/yolo26x --out-dir results/full_nms040 --no-detect
# --out-dir must be a directory under results/ that holds no committed file (so results/full/ can never be
# written by a variant); logs go to cache/<basename of out-dir>/logs/. At exit, every committed file under
# results/ is compared with HEAD (git diff) and every other file under results/ with a snapshot taken at start.
#
# Usage:  bash run_full.sh                      # all scenes, GPU picked automatically
#         SCENES="S02 S05" bash run_full.sh     # subset
#         CUDA_VISIBLE_DEVICES=1 bash run_full.sh
#         ALLOW_DIRTY=1 bash run_full.sh        # run despite uncommitted changes to tracked files (recorded)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"

SCENES=${SCENES:-"S01 S02 S03 S04 S05"}
TRACKERS="bytetrack botsort ocsort fasttrack tracktrack"
DATA=${CITYFLOW_DATASET:-$(cd "$HERE/../../dataset/AICity22_Track1_MTMC_Tracking" && pwd)}
DETS=$HERE/cache/full/dets/yolo26x
OUT=$HERE/results/full
DETECT=1
while [ $# -gt 0 ]; do
  case $1 in
    --dets-dir) DETS=$(realpath -m "$2"); shift 2 ;;
    --out-dir)  OUT=$(realpath -m "$2"); shift 2 ;;
    --no-detect) DETECT=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
LOGS=$HERE/cache/$(basename "$OUT")/logs

# Keep every cache off the 4 GB home quota.
export UV_CACHE_DIR=${UV_CACHE_DIR:-/scratch/$USER/.cache/uv}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/.cache}
export TORCH_HOME=${TORCH_HOME:-/scratch/$USER/.cache/torch}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-/scratch/$USER/.config/Ultralytics}
export CITYFLOW_DATASET=$DATA

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/run_full.log"; }
die() { log "ERROR: $*"; exit 1; }
PY() { uv run --locked --quiet python "$@"; }

mkdir -p "$LOGS"
case "$OUT" in "$HERE"/results/?*) ;; *) die "--out-dir must be a directory under results/, got $OUT" ;; esac
if [ "$OUT" != "$HERE/results/full" ] && [ -n "$(git ls-files -- "$OUT")" ]; then
  die "--out-dir $OUT holds committed files; a variant must write to a new directory"
fi
if [ "$DETECT" = 0 ]; then [ -d "$DETS" ] || die "--dets-dir $DETS does not exist"; else mkdir -p "$DETS"; fi
mkdir -p "$OUT"

# ── one instance at a time ──────────────────────────────────────────────────
exec 9>"$LOGS/.run_full.lock"
flock -n 9 || die "another run_full.sh is running"

# ── git state ───────────────────────────────────────────────────────────────
GIT_COMMIT=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  [ "${ALLOW_DIRTY:-0}" = 1 ] || die "tracked files have uncommitted changes; commit first or set ALLOW_DIRTY=1"
  GIT_DIRTY=true
else
  GIT_DIRTY=false
fi

# ── protect the existing results/ files ─────────────────────────────────────
GUARD=$LOGS/results_sha256_before.txt
REL_OUT=${OUT#"$HERE"/}
git diff --quiet HEAD -- results/ || die "committed files under results/ differ from HEAD before the run"
snapshot() { find "$HERE/results" -path "$OUT" -prune -o -type f -print0 | sort -z | xargs -0 sha256sum; }
snapshot > "$GUARD"
# directories that hold committed files (results/, results/full/, results/full/S01/, ...): no new file may appear there
COMMITTED_DIRS=$(git ls-files -- results/ | xargs -n1 dirname | sort -u)
check_guard() {
  local ok=1 n_tracked new_bad new_other
  n_tracked=$(git ls-files -- results/ | wc -l)
  # 1. every committed file under results/ (results/full/ included) is identical to HEAD and present
  if git diff --quiet HEAD -- results/; then log "committed files under results/ identical to HEAD ($n_tracked files)"
  else ok=0; log "ERROR: committed files under results/ differ from HEAD:"; { git diff --stat HEAD -- results/ || true; } | tee -a "$LOGS/run_full.log"; fi
  # 2. every file that existed at start outside the output directory is unchanged
  if sha256sum --quiet -c "$GUARD" >/dev/null 2>&1; then log "all $(wc -l <"$GUARD") files under results/ outside $REL_OUT that existed at start are unchanged"
  else ok=0; log "ERROR: files under results/ outside $REL_OUT changed or removed:"; { sha256sum --quiet -c "$GUARD" 2>&1 || true; } | tee -a "$LOGS/run_full.log"; fi
  # 3. no new file inside a directory with committed files; other new files (another variant running) are listed only
  new_bad=$(git ls-files --others -- results/ | while read -r f; do
               if grep -qxF "$(dirname "$f")" <<<"$COMMITTED_DIRS"; then echo "$f"; fi; done || true)
  new_other=$(git ls-files --others -- results/ | { grep -v "^$REL_OUT/" || true; } |
              { if [ -n "$new_bad" ]; then grep -vxF -f <(echo "$new_bad") || true; else cat; fi; } | wc -l)
  if [ -n "$new_bad" ]; then ok=0; log "ERROR: new files in directories with committed files:"; echo "$new_bad" | tee -a "$LOGS/run_full.log"; fi
  [ "$new_other" -gt 0 ] && log "note: $new_other new file(s) under results/ outside $REL_OUT (another run's output directory)"
  if [ "$ok" = 1 ]; then log "exit check passed"; else log "exit check FAILED"; fi
}
trap check_guard EXIT

# ── GPU ─────────────────────────────────────────────────────────────────────
if [ "$DETECT" = 0 ]; then
  export CUDA_VISIBLE_DEVICES=""   # tracking only: no GPU
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  # first GPU with no compute processes on it
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  GPU=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' |
        while IFS=, read -r idx uuid; do grep -qx "$uuid" <<<"$busy" || { echo "$idx"; break; }; done)
  [ -n "$GPU" ] || die "no idle GPU (nvidia-smi shows compute processes on all); set CUDA_VISIBLE_DEVICES to override"
  export CUDA_VISIBLE_DEVICES=$GPU
fi
DET_GPU=$CUDA_VISIBLE_DEVICES
if [ "$DETECT" = 1 ]; then GPU_DESC="GPU $DET_GPU ($(nvidia-smi -i "$DET_GPU" --query-gpu=name --format=csv,noheader))"
else GPU_DESC="no detection (caches from ${DETS#"$HERE"/})"; fi
# hashes of the code that runs, so a run from a dirty tree is still tied to exact files
CODE_SHA=$(sha256sum run_full.sh track.py detect.py detect_fp16b8.py nms_filter.py | awk '{printf "%s%s=%s", (NR>1?",":""), $2, $1}')
log "start: scenes [$SCENES], out ${OUT#"$HERE"/}, $GPU_DESC, commit $GIT_COMMIT dirty=$GIT_DIRTY ($CODE_SHA)"
PY track.py --check-trackers >/dev/null || die "tracker check failed"

# ── per camera ──────────────────────────────────────────────────────────────
split_of() { case $1 in S02|S05) echo validation ;; *) echo train ;; esac; }

for S in $SCENES; do
  SPLIT=$(split_of "$S")
  [ -d "$DATA/$SPLIT/$S" ] || die "missing $DATA/$SPLIT/$S"
  mkdir -p "$OUT/$S"
  for CAMDIR in "$DATA/$SPLIT/$S"/c*; do
    C=$(basename "$CAMDIR")
    NPY=$DETS/${S}_${C}.npy; STATS=$DETS/${S}_${C}.json; RES=$OUT/$S/${C}_results.json

    # 1. detection: complete = stats JSON present (written last), CUDA, float32. With --no-detect the cache
    #    must already exist.
    if [ "$DETECT" = 0 ]; then
      [ -f "$STATS" ] && [ -f "$NPY" ] || die "$S/$C: no cache in ${DETS#"$HERE"/} (--no-detect)"
    elif [ -f "$STATS" ] && PY - "$STATS" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if str(s.get("actual_device", "")).startswith("cuda") and s.get("precision") == "float32" else 1)
EOF
    then
      log "$S/$C detect: skip (cache complete)"
    else
      over=""; [ -f "$NPY" ] && over="--overwrite"   # cache without stats = interrupted run
      log "$S/$C detect: start $over"
      CUDA_VISIBLE_DEVICES=$DET_GPU PY detect.py --scen "$S" --cam "$C" --max-frames 100000000 \
          --device cuda --out-dir "$DETS" $over > "$LOGS/${S}_${C}_detect.log" 2>&1 \
        || die "$S/$C detect failed, see $LOGS/${S}_${C}_detect.log"
    fi
    N=$(PY -c "import json,sys; print(json.load(open(sys.argv[1]))['frames_processed'])" "$STATS")

    # 2. tracking: run only the trackers missing at full length
    MISSING=$(PY - "$RES" "$N" $TRACKERS <<'EOF'
import json, os, sys
res, n, trackers = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
done = set()
if os.path.exists(res):
    done = {r["tracker"] for r in json.load(open(res))["runs"] if r["n_frames"] == n}
print(" ".join(t for t in trackers if t not in done))
EOF
)
    if [ -z "$MISSING" ]; then
      log "$S/$C track: skip (all trackers at $N frames)"
    else
      log "$S/$C track: $MISSING ($N frames)"
      CUDA_VISIBLE_DEVICES="" PY track.py --scene "$S" --cams "$C" --frames "$N" --trackers $MISSING \
          --dets-dir "$DETS" --out "$RES" > "$LOGS/${S}_${C}_track.log" 2>&1 \
        || die "$S/$C track failed, see $LOGS/${S}_${C}_track.log"
    fi

    # 3. run_info: detection device + torch from the cache stats, tracking env + git from this run.
    #    Written only when tracking ran now or the block is missing, so a skipped camera keeps the
    #    commit it was actually produced with.
    if [ -z "$MISSING" ] && PY -c "import json,sys; sys.exit(0 if 'run_info' in json.load(open(sys.argv[1])) else 1)" "$RES"; then
      continue
    fi
    PY - "$RES" "$STATS" "$GIT_COMMIT" "$GIT_DIRTY" "$CODE_SHA" <<'EOF'
import json, os, platform, sys, time
from importlib.metadata import version
res, stats_path, commit, dirty, code_sha = sys.argv[1:]
r, s = json.load(open(res)), json.load(open(stats_path))
gpu = s.get("gpu") or {}
info = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
    "git_commit": commit, "git_dirty_tracked_files": dirty == "true",
    "code_sha256": dict(kv.split("=") for kv in code_sha.split(",")),
    "detection": {"device": s["actual_device"], "precision": s["precision"], "batch_size": s["batch_size"],
                  "gpu": gpu.get("name"), "compute_capability": gpu.get("compute_capability"),
                  "driver": gpu.get("driver"), "torch": s["software"]["torch"], "torch_cuda": gpu.get("torch_cuda"),
                  "cudnn": gpu.get("cudnn"), "ultralytics": s["software"]["ultralytics"],
                  "git_commit": (s.get("environment") or {}).get("git", {}).get("commit"),
                  "weights_sha256": s["weights"]["sha256"], "frames_processed": s["frames_processed"],
                  "cache": os.path.relpath(s["cache_file"]),  # relative to experiments/tracker_comparison/
                  "reference": s.get("reference"),
                  "nms": ({k: v for k, v in s["nms"].items() if k != "source_stats"} | {"source_cache": os.path.relpath(s["nms"]["source_cache"])})
                         if s.get("nms") else None},
    "tracking": {"device": "cpu", "torch": version("torch"), "ultralytics": version("ultralytics"),
                 "motmetrics": version("motmetrics"), "lap": version("lap"), "numpy": version("numpy")},
}
if info["detection"]["git_commit"] != commit:
    print(f"WARNING: detection cache made at {info['detection']['git_commit']}, tracking at {commit}", file=sys.stderr)
r["run_info"] = info
tmp = res + ".tmp"
json.dump(r, open(tmp, "w"), indent=2); open(tmp, "a").write("\n"); os.replace(tmp, res)
EOF
  done
done
log "done"
