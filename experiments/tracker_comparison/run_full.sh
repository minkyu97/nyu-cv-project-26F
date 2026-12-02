#!/usr/bin/env bash
# run_full.sh — PROPOSAL, not yet run.
#
# Full-length tracker comparison on every camera of CityFlowV2 S01–S05:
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
LOGS=$HERE/cache/full/logs

# Keep every cache off the 4 GB home quota.
export UV_CACHE_DIR=${UV_CACHE_DIR:-/scratch/$USER/.cache/uv}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/.cache}
export TORCH_HOME=${TORCH_HOME:-/scratch/$USER/.cache/torch}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-/scratch/$USER/.config/Ultralytics}
export CITYFLOW_DATASET=$DATA

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/run_full.log"; }
die() { log "ERROR: $*"; exit 1; }
PY() { uv run --locked --quiet python "$@"; }

mkdir -p "$DETS" "$OUT" "$LOGS"
case "$OUT" in "$HERE/results/full") ;; *) die "OUT must be results/full, got $OUT" ;; esac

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
snapshot() { find "$HERE/results" -path "$OUT" -prune -o -type f -print0 | sort -z | xargs -0 sha256sum; }
snapshot > "$GUARD"
check_guard() {
  if snapshot | diff -q "$GUARD" - >/dev/null; then log "results/ outside results/full unchanged ($(wc -l <"$GUARD") files)"
  else log "ERROR: files under results/ outside results/full changed:"; snapshot | diff "$GUARD" - | tee -a "$LOGS/run_full.log"; fi
}
trap check_guard EXIT

# ── GPU ─────────────────────────────────────────────────────────────────────
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  # first GPU with no compute processes on it
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  GPU=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' |
        while IFS=, read -r idx uuid; do grep -qx "$uuid" <<<"$busy" || { echo "$idx"; break; }; done)
  [ -n "$GPU" ] || die "no idle GPU (nvidia-smi shows compute processes on all); set CUDA_VISIBLE_DEVICES to override"
  export CUDA_VISIBLE_DEVICES=$GPU
fi
DET_GPU=$CUDA_VISIBLE_DEVICES
log "start: scenes [$SCENES], GPU $DET_GPU ($(nvidia-smi -i "$DET_GPU" --query-gpu=name --format=csv,noheader)), commit $GIT_COMMIT dirty=$GIT_DIRTY"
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

    # 1. detection: complete = stats JSON present (detect.py writes it last), CUDA, float32
    if [ -f "$STATS" ] && PY - "$STATS" <<'EOF'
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
    PY - "$RES" "$STATS" "$GIT_COMMIT" "$GIT_DIRTY" <<'EOF'
import json, os, platform, sys, time
from importlib.metadata import version
res, stats_path, commit, dirty = sys.argv[1:]
r, s = json.load(open(res)), json.load(open(stats_path))
gpu = s.get("gpu") or {}
info = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
    "git_commit": commit, "git_dirty_tracked_files": dirty == "true",
    "detection": {"device": s["actual_device"], "precision": s["precision"], "batch_size": s["batch_size"],
                  "gpu": gpu.get("name"), "compute_capability": gpu.get("compute_capability"),
                  "driver": gpu.get("driver"), "torch": s["software"]["torch"], "torch_cuda": gpu.get("torch_cuda"),
                  "cudnn": gpu.get("cudnn"), "ultralytics": s["software"]["ultralytics"],
                  "git_commit": (s.get("environment") or {}).get("git", {}).get("commit"),
                  "weights_sha256": s["weights"]["sha256"], "frames_processed": s["frames_processed"],
                  "cache": os.path.relpath(s["cache_file"])},  # relative to experiments/tracker_comparison/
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
