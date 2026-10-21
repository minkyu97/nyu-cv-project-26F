#!/usr/bin/env bash
# Log GPU clocks / power / throttle reasons every 5 s (for detecting the laptop's SW power cap).
#   usage: gpu_watch.sh <log file>     (runs until killed)
LOG="${1:-logs/gpu_watch.log}"
echo "time,util_pct,sm_mhz,max_sm_mhz,power_w,pstate,sw_power_cap,hw_slowdown,sw_thermal,hw_thermal,temp_c" >> "$LOG"
while true; do
  printf '%s,%s\n' "$(date +%F_%T)" "$(nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,power.draw,pstate,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_slowdown,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,temperature.gpu --format=csv,noheader,nounits | tr -d ' ')" >> "$LOG"
  sleep 5
done
