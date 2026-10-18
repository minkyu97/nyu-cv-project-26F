#!/usr/bin/env bash
# Run a command inside its own cgroup scope with a hard RAM cap, so an OOM kills only this job
# (not WSL's init.scope, which takes the whole distro down). Also logs GPU/RAM usage every 10 s.
#   usage: run_safe.sh <MemoryMax, e.g. 18G> <log file> <command...>
set -u
MEM="$1"; shift
LOG="$1"; shift
MON="${LOG%.log}.mon"
: > "$MON"
(
  while sleep 10; do
    printf '%s gpu_used_MiB=%s mem_avail_MiB=%s\n' "$(date +%T)" \
      "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)" \
      "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" >> "$MON"
  done
) &
MON_PID=$!
systemd-run --user --scope -p MemoryMax="$MEM" -p MemorySwapMax=2G --quiet \
  env YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True "$@" > "$LOG" 2>&1
RC=$?
kill "$MON_PID" 2>/dev/null
echo "exit code: $RC" >> "$LOG"
exit $RC
