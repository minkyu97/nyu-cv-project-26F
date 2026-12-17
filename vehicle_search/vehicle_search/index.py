"""Search index on disk (format version 1): write_index() and load_index(), which validates the directory.

  manifest.json    build information: format version, scenarios, cameras, counts, resolved configuration, models, ...
  sightings.json   one record per sighting, in the row order of the embeddings
  embeddings.npy   float32 [N, D], L2-normalised, row i = sighting i
  boxes.npz        rows [M, 6] = (frame, x, y, w, h, score) and offsets [N + 1]: sighting i owns rows[offsets[i]:offsets[i + 1]]
  thumbs/<sighting_id>.jpg   crop of the sighting's largest box
  gt_labels.json   optional, evaluation only: sighting id -> GT vehicle id or -1
  groups.json      optional, with the manifest entry `linking` (link.py): sighting id -> group id
"""
import json
import math
import numbers
import os
import re
import shutil
from dataclasses import dataclass, field

import numpy as np

from . import cache

FORMAT_VERSION = 1
MANIFEST_FIELDS = ("format_version", "created_utc", "scenarios", "cameras", "counts", "config", "models", "embedding_dim",
                   "matching", "threshold", "code")
SIGHTING_FIELDS = ("sighting_id", "scenario", "camera", "track_id", "first_frame", "last_frame", "num_detections",
                   "start_time", "end_time", "embedding_frames", "thumbnail")
# matching method -> names of its parameters (manifest["matching"]["params"]); search.MATCHING implements them
MATCHING_PARAMS = {"cosine": (), "xcam_dba": ("k", "alpha")}
MATCHING_METHODS = tuple(MATCHING_PARAMS)
NORM_TOL = 1e-3
GROUPS_FILE = "groups.json"
LINK_METHODS = ("components", "average", "mutual_knn")  # link.METHODS
LINK_GATES = ("none", "max_gap", "range")  # link.GATES
GROUP_SCORES = ("max", "mean", "top3_mean")  # suggest.GROUP_SCORES
LINKING_FIELDS = ("method", "params", "similarity", "gate", "group_score", "groups", "created_utc")


class IndexFormatError(ValueError):
    pass


def matching_error(method, params):
    """None if `method` is known and `params` are exactly its parameters with valid values, else the reason."""
    if method not in MATCHING_PARAMS:
        return f"unknown matching method {method!r}"
    if set(params) != set(MATCHING_PARAMS[method]):
        return f"matching params of {method} must be {sorted(MATCHING_PARAMS[method]) or 'empty'}, got {sorted(params)}"
    if method == "xcam_dba":
        k, a = params["k"], params["alpha"]
        if not (isinstance(k, int) and not isinstance(k, bool) and k >= 1):
            return f"matching param k of xcam_dba must be an integer >= 1, got {k!r}"
        if not (isinstance(a, numbers.Real) and not isinstance(a, bool) and math.isfinite(a) and a > 0):  # 0 ** 0 == 1
            return f"matching param alpha of xcam_dba must be a finite number > 0, got {a!r}"
    return None


def sighting_id(scen, cam, tid):
    return f"{scen}_{cam}_{int(tid):06d}"


@dataclass
class Index:
    path: str
    manifest: dict
    sightings: list
    embeddings: np.ndarray
    box_rows: np.ndarray
    box_offsets: np.ndarray
    groups: np.ndarray | None = None  # group id per row (int64 [N]) when the index holds a linking, else None
    derived: dict = field(default_factory=dict, repr=False, compare=False)  # gallery data derived by a matching method (search.py)

    def __len__(self):
        return len(self.sightings)

    def boxes(self, i):
        """Per-frame boxes of sighting i: rows (frame, x, y, w, h, score)."""
        return self.box_rows[self.box_offsets[i]:self.box_offsets[i + 1]]

    def thumbnail(self, i):
        return os.path.join(self.path, self.sightings[i]["thumbnail"])


def check_output(out):
    """Raise unless `out` is absent, an empty directory or an index (manifest.json with format_version); only these
    are replaced by write_index()."""
    if not os.path.lexists(out):
        return
    if os.path.isdir(out) and not os.path.islink(out):
        if not os.listdir(out):
            return
        try:
            with open(os.path.join(out, "manifest.json")) as f:
                m = json.load(f)
            if isinstance(m, dict) and "format_version" in m:
                return
        except (OSError, ValueError):
            pass
    raise FileExistsError(f"{out} exists and is neither an index nor an empty directory; choose another output path")


def write_index(out, manifest, sightings, embeddings, box_rows, box_offsets, thumbs, gt_labels=None):
    """Write the index into a temporary directory next to `out`, validate it, then put it in place of `out`.
    thumbs: {sighting id: JPEG bytes}; gt_labels: dict written as gt_labels.json, or None."""
    out = os.path.abspath(out)
    check_output(out)
    tmp, old = f"{out}.tmp{os.getpid()}", f"{out}.old{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "thumbs"))
    for s in sightings:
        with open(os.path.join(tmp, s["thumbnail"]), "wb") as f:
            f.write(thumbs[s["sighting_id"]])
    np.save(os.path.join(tmp, "embeddings.npy"), np.asarray(embeddings, np.float32))
    np.savez(os.path.join(tmp, "boxes.npz"), rows=np.asarray(box_rows, np.float32).reshape(-1, 6), offsets=np.asarray(box_offsets, np.int64))
    cache.write_json(os.path.join(tmp, "sightings.json"), sightings, indent=None)
    cache.write_json(os.path.join(tmp, "manifest.json"), manifest)
    if gt_labels is not None:
        cache.write_json(os.path.join(tmp, "gt_labels.json"), gt_labels)
    load_index(tmp)
    if os.path.exists(out):
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)
    return out


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


SIGHTING_TYPES = dict(sighting_id=str, scenario=str, camera=str, track_id=_is_int, first_frame=_is_int, last_frame=_is_int,
                      num_detections=_is_int, start_time=_is_num, end_time=_is_num, thumbnail=str,
                      embedding_frames=lambda v: isinstance(v, list) and all(_is_int(x) for x in v))


def _type_ok(v, t):
    return isinstance(v, t) if isinstance(t, type) else t(v)


def load_index(path, linking=True):
    """Load and validate an index directory -> Index. Raises IndexFormatError on any inconsistency.
    linking=False skips the optional linking (groups is None even when the manifest has a linking entry), so that
    link.write_linking() and link.remove_linking() can replace or remove a linking that does not validate."""
    def fail(msg):
        raise IndexFormatError(f"invalid index {path}: {msg}")

    def read_json(name):
        try:
            with open(os.path.join(path, name)) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            fail(f"{name} cannot be parsed: {e}")

    for name in ("manifest.json", "sightings.json", "embeddings.npy", "boxes.npz"):
        if not os.path.isfile(os.path.join(path, name)):
            fail(f"{name} is missing")
    manifest = read_json("manifest.json")
    if not isinstance(manifest, dict):
        fail("manifest.json must hold a JSON object")
    if not _is_int(manifest.get("format_version")) or manifest["format_version"] != FORMAT_VERSION:
        fail(f"format_version {manifest.get('format_version')!r} is not supported (this reader supports {FORMAT_VERSION})")
    missing = [k for k in MANIFEST_FIELDS if k not in manifest]
    if missing:
        fail(f"manifest.json lacks {', '.join(missing)}")
    matching, counts = manifest["matching"], manifest["counts"]
    if not isinstance(matching, dict) or not isinstance(matching.get("method"), str) or not isinstance(matching.get("params"), dict):
        fail(f"matching must be an object with a string method and an object params, got {matching!r}")
    err = matching_error(matching["method"], matching["params"])
    if err:
        fail(err)
    t = manifest["threshold"]
    if t is not None and not (_is_num(t) and math.isfinite(t)):
        fail(f"threshold must be null or a finite number, got {t!r}")
    for key in ("config", "models"):
        if not isinstance(manifest[key], dict) or not isinstance(manifest[key].get("embedder"), dict):
            fail(f"{key} must be an object holding an embedder object, got {manifest[key]!r}")
    for key in ("scenarios", "cameras"):
        if not isinstance(manifest[key], list):
            fail(f"{key} must be a list, got {manifest[key]!r}")
    if not isinstance(counts, dict) or not _is_int(counts.get("sightings")):
        fail(f"counts must be an object with an integer sightings, got {counts!r}")
    if not _is_int(manifest["embedding_dim"]):
        fail(f"embedding_dim must be an integer, got {manifest['embedding_dim']!r}")
    sightings = read_json("sightings.json")
    if not isinstance(sightings, list):
        fail("sightings.json must hold a JSON list")
    try:
        E = np.load(os.path.join(path, "embeddings.npy"), allow_pickle=False)
        z = np.load(os.path.join(path, "boxes.npz"), allow_pickle=False)
        if not isinstance(E, np.ndarray):
            fail("embeddings.npy must hold one array")
        if not hasattr(z, "files"):
            fail("boxes.npz must be an .npz archive")
        with z:
            if "rows" not in z.files or "offsets" not in z.files:
                fail("boxes.npz must hold the arrays rows and offsets")
            rows, offsets = z["rows"], z["offsets"]
    except IndexFormatError:
        raise
    except Exception as e:  # any parser error of a corrupt file (zipfile, zlib, numpy format, unsupported compression, ...)
        fail(f"embeddings.npy or boxes.npz cannot be read: {type(e).__name__}: {e}")
    n = len(sightings)
    if counts["sightings"] != n:
        fail(f"manifest counts {counts['sightings']} sightings, sightings.json holds {n}")
    if E.dtype != np.float32 or E.ndim != 2:
        fail(f"embeddings.npy must be a float32 matrix, got {E.dtype} with shape {E.shape}")
    if E.shape[0] != n:
        fail(f"embeddings.npy has {E.shape[0]} rows, sightings.json holds {n} sightings")
    if E.shape[1] != manifest["embedding_dim"]:
        fail(f"embeddings have dimension {E.shape[1]}, manifest says {manifest['embedding_dim']}")
    if not np.isfinite(E).all():
        fail("embeddings contain non-finite values")
    norms = np.linalg.norm(E, axis=1)
    bad = np.where(np.abs(norms - 1) > NORM_TOL)[0]
    if len(bad):
        fail(f"{len(bad)} embeddings are not L2-normalised (row {bad[0]} has norm {norms[bad[0]]:.4f})")
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.issubdtype(rows.dtype, np.number):
        fail(f"boxes.npz rows must be a numeric array of shape [M, 6], got {rows.dtype} {rows.shape}")
    if not np.issubdtype(offsets.dtype, np.integer):
        fail(f"boxes.npz offsets must be integers, got {offsets.dtype}")
    offsets = offsets.astype(np.int64)  # unsigned offsets would wrap in np.diff
    if offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != len(rows) or (np.diff(offsets) < 0).any():
        fail(f"boxes.npz offsets must be integers, non-decreasing, shape [{n + 1}], from 0 to {len(rows)}")
    ids = set()
    for i, s in enumerate(sightings):
        if not isinstance(s, dict):
            fail(f"sighting {i} must be a JSON object")
        lack = [k for k in SIGHTING_FIELDS if k not in s]
        if lack:
            fail(f"sighting {i} lacks {', '.join(lack)}")
        wrong = [k for k in SIGHTING_FIELDS if not _type_ok(s[k], SIGHTING_TYPES[k])]
        if wrong:
            fail(f"sighting {i} has fields of the wrong type: {', '.join(wrong)}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", s["sighting_id"]):
            fail(f"sighting {i} has an invalid id {s['sighting_id']!r} (letters, digits, '_' and '-' only)")
        if s["thumbnail"] != f"thumbs/{s['sighting_id']}.jpg":
            fail(f"sighting {s['sighting_id']} has thumbnail {s['thumbnail']!r}, expected 'thumbs/{s['sighting_id']}.jpg'")
        if s["sighting_id"] in ids:
            fail(f"duplicate sighting id {s['sighting_id']}")
        ids.add(s["sighting_id"])
        if s["num_detections"] != offsets[i + 1] - offsets[i]:
            fail(f"sighting {s['sighting_id']} has {s['num_detections']} detections but {offsets[i + 1] - offsets[i]} box rows")
        if not os.path.isfile(os.path.join(path, s["thumbnail"])):
            fail(f"thumbnail {s['thumbnail']} is missing")
    if os.path.exists(os.path.join(path, "gt_labels.json")):  # optional, evaluation only
        gt = read_json("gt_labels.json")
        labels = gt.get("labels") if isinstance(gt, dict) else None
        if not isinstance(labels, dict):
            fail("gt_labels.json must hold an object with a labels object")
        if set(labels) != ids:
            fail(f"gt_labels.json labels must cover exactly the sighting ids ({len(set(labels) - ids)} unknown, {len(ids - set(labels))} missing)")
        wrong = [k for k, v in labels.items() if not _is_int(v)]
        if wrong:
            fail(f"gt_labels.json labels must be integers (GT vehicle id or -1); {len(wrong)} are not, e.g. {wrong[0]}")
    groups = _load_groups(path, manifest, sightings, fail, read_json) if linking and "linking" in manifest else None
    return Index(path, manifest, sightings, E, rows, offsets, groups)


def _load_groups(path, manifest, sightings, fail, read_json):
    """Validate the optional linking (manifest entry `linking` and groups.json) -> group id per row, int64 [N]."""
    entry = manifest["linking"]
    if not isinstance(entry, dict):
        fail(f"linking must be an object, got {entry!r}")
    lack = [k for k in LINKING_FIELDS if k not in entry]
    if lack:
        fail(f"linking lacks {', '.join(lack)}")
    if entry["method"] not in LINK_METHODS:
        fail(f"unknown linking method {entry['method']!r}")
    params, gate = entry["params"], entry["gate"]
    if not isinstance(params, dict) or not _is_num(params.get("threshold")) or not math.isfinite(params["threshold"]):
        fail(f"linking params must be an object with a finite threshold, got {params!r}")
    if not isinstance(gate, dict) or gate.get("name") not in LINK_GATES or not isinstance(gate.get("params"), dict):
        fail(f"linking gate must be an object with a known name ({', '.join(LINK_GATES)}) and an object params, got {gate!r}")
    from . import link  # imports this module; only needed for an index with a linking
    try:
        link.make_gate(gate)
        link.check_params(entry["method"], params["threshold"], params.get("k"))
    except (TypeError, ValueError) as e:
        fail(f"linking parameters are invalid: {e}")
    if entry["group_score"] not in GROUP_SCORES:
        fail(f"unknown group score {entry['group_score']!r}")
    if entry["similarity"] != "cosine" or not _is_int(entry["groups"]):
        fail(f"linking similarity must be 'cosine' and groups an integer, got {entry['similarity']!r} and {entry['groups']!r}")
    if not os.path.isfile(os.path.join(path, GROUPS_FILE)):
        fail(f"the manifest has a linking entry but {GROUPS_FILE} is missing")
    g = read_json(GROUPS_FILE)
    if not isinstance(g, dict) or not isinstance(g.get("groups"), dict):
        fail(f"{GROUPS_FILE} must hold an object with a groups object")
    if g.get("linking") != entry:
        fail(f"{GROUPS_FILE} was written for another linking than the manifest's entry; run the linking again")
    ids = [s["sighting_id"] for s in sightings]
    if set(g["groups"]) != set(ids):
        fail(f"{GROUPS_FILE} must cover exactly the sighting ids ({len(set(g['groups']) - set(ids))} unknown, "
             f"{len(set(ids) - set(g['groups']))} missing)")
    vals = [g["groups"][i] for i in ids]
    if not all(_is_int(v) for v in vals):
        fail(f"{GROUPS_FILE} group ids must be integers")
    groups = np.array(vals, np.int64)
    n = int(groups.max()) + 1 if len(groups) else 0
    if len(groups) and (groups.min() < 0 or len(np.unique(groups)) != n):
        fail(f"{GROUPS_FILE} group ids must be 0, 1, ..., G - 1 without gaps")
    if n != entry["groups"]:
        fail(f"linking counts {entry['groups']} groups, {GROUPS_FILE} holds {n}")
    scenario, last = {}, {}  # group -> its scenario; (group, camera) -> (sighting id, latest last frame so far)
    for x, s in sorted(zip(groups.tolist(), sightings), key=lambda t: (t[0], t[1]["camera"], t[1]["first_frame"], t[1]["last_frame"])):
        if scenario.setdefault(x, s["scenario"]) != s["scenario"]:
            fail(f"group {x} holds sightings of two scenarios")
        prev = last.get((x, s["camera"]))
        if prev is not None and prev[1] >= s["first_frame"]:
            fail(f"group {x} holds two sightings of camera {s['camera']} whose frame ranges overlap ({prev[0]}, {s['sighting_id']})")
        if prev is None or s["last_frame"] > prev[1]:
            last[(x, s["camera"])] = (s["sighting_id"], s["last_frame"])
    return groups
