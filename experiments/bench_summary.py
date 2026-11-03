"""Summarize the un-throttled re-run: per-step speed/VRAM plus the GPU clock/power/throttle state during that step
(from logs/gpu_watch.log), so every reported fps can be checked against the GPU condition it was measured in."""
import csv
import datetime as dt
import glob
import json
import os
import re

import numpy as np

from common import OUT, ROOT, save_json

LOGS = os.path.join(ROOT, "logs")
fmt = "%Y-%m-%d_%H:%M:%S"
steps, cur = [], {}
for line in open(os.path.join(LOGS, "rerun_steps.log")):
    m = re.match(r"(\S+) (START|END)\s+(\S+)(?: rc=(\d+))? \| other GPU apps:\s*(.*)", line.strip())
    if not m:
        continue
    t, kind, name, rc, apps = m.groups()
    if kind == "START":
        cur[name] = dict(name=name, start=dt.datetime.strptime(t, fmt), apps_start=apps.split())
    else:
        s = cur.pop(name)
        s.update(end=dt.datetime.strptime(t, fmt), rc=int(rc), apps_end=apps.split())
        steps.append(s)

watch = []
with open(os.path.join(LOGS, "gpu_watch.log")) as f:
    for r in csv.reader(f):
        if not r or r[0] == "time" or len(r) < 10:
            continue
        try:
            watch.append(dict(t=dt.datetime.strptime(r[0], fmt), util=float(r[1]), sm=float(r[2]), power=float(r[4]),
                              pstate=r[5], swcap=r[6] == "Active", hwslow=r[7] == "Active", swthermal=r[8] == "Active",
                              hwthermal=r[9] == "Active", temp=float(r[10]) if len(r) > 10 else float("nan")))
        except ValueError:
            continue


def gpu_state(s):
    w = [x for x in watch if s["start"] <= x["t"] <= s["end"] and x["util"] >= 20]  # YOLO runs at ~20-40% util (CPU-bound)
    if not w:
        return {}
    sm = np.array([x["sm"] for x in w])
    return dict(samples=len(w), sm_p10=float(np.percentile(sm, 10)), sm_p50=float(np.median(sm)),
                sm_p90=float(np.percentile(sm, 90)), power_p50=float(np.median([x["power"] for x in w])),
                swcap_frac=float(np.mean([x["swcap"] for x in w])), swthermal_frac=float(np.mean([x["swthermal"] for x in w])),
                hw_frac=float(np.mean([x["hwslow"] or x["hwthermal"] for x in w])),
                temp_max=float(np.nanmax([x["temp"] for x in w])) if any(x["temp"] == x["temp"] for x in w) else float("nan"))


def result_of(name):
    if name == "matmul":
        tf = [float(v) for v in re.findall(r"([\d.]+) TFLOPS", open(os.path.join(LOGS, "bench2_matmul.log")).read())]
        return dict(tflops=float(np.median(tf))) if tf else {}
    if name.startswith("yolo1k_"):
        _, m, sz = name.split("_")
        p = os.path.join(OUT, f"exp2_bench3_{m}_{sz}_S02_clip.json")
        d = json.load(open(p))["S02_c009"] if os.path.exists(p) else {}
        return {k: d[k] for k in ("fps", "fps_warm") if k in d}
    if name.startswith("yolo_") and name != "yolo_s05_full":
        _, m, sz = name.split("_")
        p = os.path.join(OUT, f"exp2_bench2_{m}_{sz}_S02_clip.json")
        return dict(fps=json.load(open(p))["S02_c009"]["fps"]) if os.path.exists(p) else {}
    if name.startswith("sam"):
        tag = {"sam31_obj16_b4": "exp1_sam3.1_S02_c009_1_300_car_bench2.json",
               "sam31_obj32_b2": "exp1_sam3.1_S02_c009_1_300_car_obj32b2_bench2.json",
               "sam3_90": "exp1_sam3_S02_c009_1_90_car_bench2.json"}[name]
        p = os.path.join(OUT, tag)
        if not os.path.exists(p):
            return {}
        d = json.load(open(p))
        return {k: d[k] for k in ("fps", "peak_vram_alloc_gib", "peak_rss_gib", "build_s", "add_prompt_s")}
    if name == "embed":
        txt = open(os.path.join(LOGS, "bench2_embed.log")).read()
        return {m: float(v) for m, v in re.findall(r"(\S+) S02: \(\d+, \d+\) in [\d.]+s \((\d+) img/s\)", txt)}
    if name == "yolo_s05_full":
        p = os.path.join(OUT, "exp2_yolo26x_640_bytetrack_S05.json")
        d = json.load(open(p)) if os.path.exists(p) else {}
        fr = [v["frames"] for v in d.values()]
        return dict(frames=int(sum(fr)), fps_mean=float(np.mean([v["fps"] for v in d.values()]))) if d else {}
    return {}


rows = []
for s in steps:
    r = dict(step=s["name"], rc=s["rc"], minutes=(s["end"] - s["start"]).total_seconds() / 60,
             other_gpu_apps=sorted(set(s["apps_start"]) | set(s["apps_end"])), gpu=gpu_state(s), result=result_of(s["name"]))
    rows.append(r)
    g = r["gpu"]
    print(f"{r['step']:16} rc={r['rc']} {r['minutes']:5.1f} min | SM MHz p10/p50/p90 "
          f"{g.get('sm_p10', 0):.0f}/{g.get('sm_p50', 0):.0f}/{g.get('sm_p90', 0):.0f} power {g.get('power_p50', 0):.0f} W "
          f"powercap {g.get('swcap_frac', 0):.0%} thermal {g.get('swthermal_frac', 0):.0%} hw {g.get('hw_frac', 0):.0%} "
          f"Tmax {g.get('temp_max', float('nan')):.0f}C | "
          f"apps {len(r['other_gpu_apps'])} | {r['result']}")
save_json(rows, "bench2_summary.json")
