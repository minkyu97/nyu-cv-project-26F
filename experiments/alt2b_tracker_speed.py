"""Alt C2b: CPU cost of each tracker (ms per frame) on the cached YOLO26x detections of the S05 subset."""
import collections
import os
import time

import numpy as np

from arch_lib import make_tracker, track_step
from common import OUT, save_json

CAMS = ["c010", "c016", "c020", "c025", "c029", "c033"]
res = {}
for name in ["bytetrack", "botsort", "ocsort", "deepocsort", "fasttrack", "tracktrack"]:
    frames, dt = 0, 0.0
    for cam in CAMS:
        d = np.load(os.path.join(OUT, "alt", "dets", "yolo26x", f"S05_{cam}.npy"))
        by_f = collections.defaultdict(list)
        for r in d:
            by_f[int(r[0])].append(r[1:])
        tr = make_tracker(name)
        t = time.perf_counter()
        for f in range(1, 1001):
            track_step(tr, f, by_f.get(f, []))
        dt += time.perf_counter() - t
        frames += 1000
    res[name] = dict(ms_per_frame=dt / frames * 1e3)
    print(f"{name:11} {res[name]['ms_per_frame']:.2f} ms/frame", flush=True)
save_json(res, "alt2b_tracker_speed.json")
