#!/usr/bin/env bash
# Exits with an alert line when the GPU looks throttled (>= 30 s of: util >= 50% and SM clock < 1000 MHz, or the
# SW power cap / HW slowdown / HW thermal flag active, or >= 85 C) while the re-run is active; exits quietly when it is done.
cd "$(dirname "$0")"
LOG=logs/gpu_watch.log
until [ -f logs/rerun.started ]; do sleep 10; done
bad=0
while [ ! -f logs/rerun.done ]; do
  IFS=, read -r t util sm maxsm pw pstate swcap hwslow swth hwth temp <<< "$(tail -1 "$LOG")"
  if [ "${util:-0}" -ge 50 ] 2>/dev/null && { [ "${sm:-9999}" -lt 1000 ] || [ "$swcap" = Active ] || [ "$hwslow" = Active ] || [ "$hwth" = Active ] || [ "${temp:-0}" -ge 85 ]; }; then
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
