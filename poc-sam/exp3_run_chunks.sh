#!/usr/bin/env bash
# Exp 3: run SAM3.1 over a whole camera video in overlapping 300-frame chunks (one process per chunk,
# each under a RAM cap; the model never sees more than one chunk, so VRAM stays bounded).
#   usage: exp3_run_chunks.sh <scen> <cam> [chunk_len=300] [overlap=30]
set -u
cd "$(dirname "$0")"
SCEN=$1; CAM=$2; L=${3:-300}; O=${4:-30}; MAXF=${5:-0}
N=$(.venv/bin/python -c "from common import num_frames; print(num_frames('$SCEN', '$CAM'))")
[ "$MAXF" -gt 0 ] && [ "$MAXF" -lt "$N" ] && N=$MAXF
START=1
while [ "$START" -le "$N" ]; do
  LEN=$(( N - START + 1 < L ? N - START + 1 : L ))
  GPU_FRACTION=${GPU_FRACTION:-0.85} ./run_safe.sh 18G "logs/exp3_${SCEN}_${CAM}_${START}.log" .venv/bin/python exp1_sam_clip.py --version sam3.1 \
    --scen "$SCEN" --cam "$CAM" --start "$START" --length "$LEN" --prompt car --max-obj 32 --batch "${BATCH:-2}" --tag _chunk --no-eval
  echo "chunk $START+$LEN: $(tail -1 logs/exp3_${SCEN}_${CAM}_${START}.log)"
  rm -rf "cache/frames/${SCEN}_${CAM}_${START}_${LEN}"   # frames are only needed while the chunk runs
  [ $(( START + LEN - 1 )) -ge "$N" ] && break
  START=$(( START + L - O ))
done
