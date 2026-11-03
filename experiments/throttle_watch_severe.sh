#!/usr/bin/env bash
# Severe-throttle detector (the original problem: SW power cap, 225-577 MHz): alert on >= 30 s of util >= 50% with
# SM clock < 700 MHz (the SW power cap flag alone also shows at normal ~1.8 GHz boost). Mild thermal slowdown (~1.1 GHz at 86-87 C) is logged, not alerted.
cd "$(dirname "$0")"
LOG=logs/gpu_watch.log
until [ -f logs/rerun.started ]; do sleep 10; done
bad=0
while [ ! -f logs/rerun.done ]; do
  IFS=, read -r t util sm maxsm pw pstate swcap hwslow swth hwth temp <<< "$(tail -1 "$LOG")"
  if [ "${util:-0}" -ge 50 ] 2>/dev/null && [ "${sm:-9999}" -lt 700 ]; then
    bad=$((bad + 1))
  else
    bad=0
  fi
  if [ $bad -ge 6 ]; then
    echo "THROTTLE during: $(grep START logs/rerun_steps.log | tail -1)"
    tail -6 "$LOG"
    exit 0
  fi
  sleep 5
done
echo "re-run finished without sustained throttling"
