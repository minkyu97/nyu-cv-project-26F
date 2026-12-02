"""Stage caches: keys from the resolved stage configuration and the upstream key, atomic writes (temporary file + rename).

Layout: <cache>/<stage>/<key>/config.json (what the key stands for) and one file per camera, <scenario>_<camera>.npz.
"""
import hashlib
import json
import os

import numpy as np


def stage_key(stage, config, upstream=None):
    """Key of a stage output: hash of its stage name, resolved configuration and upstream key (order-independent)."""
    blob = json.dumps(dict(stage=stage, config=config, upstream=upstream), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class Stage:
    """One cached stage output: <cache>/<stage>/<key>/<scenario>_<camera>.npz"""

    def __init__(self, cache, stage, config, upstream=None):
        self.name, self.config, self.upstream = stage, config, upstream
        self.key = stage_key(stage, config, upstream)
        self.dir = os.path.join(cache, stage, self.key)

    def path(self, scen, cam):
        return os.path.join(self.dir, f"{scen}_{cam}.npz")

    def has(self, scen, cam):
        return os.path.exists(self.path(scen, cam))

    def load(self, scen, cam):
        with np.load(self.path(scen, cam)) as z:
            return {k: z[k] for k in z.files}

    def prepare(self):
        """Create the stage directory with its config.json."""
        os.makedirs(self.dir, exist_ok=True)
        meta = os.path.join(self.dir, "config.json")
        if not os.path.exists(meta):
            write_json(meta, dict(stage=self.name, key=self.key, upstream=self.upstream, config=self.config))

    def save(self, scen, cam, **arrays):
        self.prepare()
        write_npz(self.path(scen, cam), **arrays)


def _tmp(path):
    return f"{path}.tmp{os.getpid()}"


def write_npz(path, **arrays):
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def write_json(path, obj, indent=1):
    tmp = _tmp(path)
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def write_bytes(path, data):
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
