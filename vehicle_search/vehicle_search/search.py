"""Search over an index: query photo -> embedding -> scores against all sighting embeddings -> ranked sightings.

  Searcher(index_path, checkpoint=None, device="auto")     loads the index and the embedder that built it
  Searcher.search(image, top_k=10, threshold="manifest", scenario=None, cameras=None, exclude_cameras=None)
  Searcher.search_embedding(vector, ...)                    the same ranking for an embedding already computed
  search_embedding(index, vector, ..., scores=None)         the same without a Searcher (no model, no torch); scores: the
                                                            query's scores from score(), to rank without scoring again
  score(query_embeddings, index)                            query x sighting scores, by manifest["matching"]["method"]
                                                            (cosine, or xcam_dba: cosine after cross-camera DBA of the gallery)
  sighting_frames(index, row, n=3, dataset_root=None, box_color=BOX_COLOR, frames=None)   frames of a sighting, box drawn

The search is exact: one matrix product over all sightings, then a stable sort (equal scores keep the row order).
Threshold: hits with a score below it are dropped; `found` is False when no hit remains. "manifest" takes the index's
`threshold`, where null means no cut.

  uv run python -m vehicle_search.search --index cache/indexes/s05_default --image photo.jpg --top-k 10
"""
import argparse
import json
import math
import numbers
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config, crops, dataset
from .index import load_index

MANIFEST = "manifest"  # threshold argument: take the index's threshold
SEEK_GAP = 15  # sighting_frames: frames up to this gap are decoded sequentially instead of seeking
BOX_COLOR = (255, 0, 0)  # RGB


def _dot(Q, E):
    """Dot products of the L2-normalised rows of Q with the rows of E. np.einsum instead of a BLAS product: the scores of
    a query are bit-identical whether it is scored alone (the demo) or in a batch (the experiments), and a single query
    starts no BLAS threads."""
    n = np.sqrt(np.einsum("qd,qd->q", Q, Q))[:, None]
    if (n == 0).any():
        raise ValueError("a query embedding is zero; its cosine similarity is undefined")
    return np.einsum("qd,nd->qn", Q / n, E)


def cosine(Q, index):
    """Dot product of the L2-normalised queries (rows of Q) and the sighting embeddings (unit length in the index)."""
    return _dot(Q, index.embeddings)


def xcam_dba_gallery(E, scenarios, cameras, k, alpha):
    """Cross-camera database-side augmentation of the sighting embeddings E [N, D] (unit length): each sighting becomes
    the L2-normalised sum of itself and its k most similar sightings of the other cameras of its scenario, each weighted
    by max(cosine, 0) ** alpha with alpha > 0 (itself by its squared norm ** alpha, i.e. 1; alpha = 0 would give a
    neighbour of negative cosine the weight 0 ** 0 = 1). Fewer than k such sightings: all of them.
    Equal similarities: the lower row first. Computed in float64, one scenario at a time (memory grows with the square of
    the largest scenario, not of the index) -> float64 [N, D]."""
    if not alpha > 0:
        raise ValueError(f"alpha must be > 0, got {alpha!r}")
    E = np.asarray(E, np.float64)
    scenarios, cameras = np.asarray(scenarios), np.asarray(cameras)
    out = np.empty_like(E)
    for sc in np.unique(scenarios):
        rows = np.flatnonzero(scenarios == sc)  # increasing, so ties keep the order of the index
        out[rows] = _xcam_dba_block(E[rows], cameras[rows], k, alpha)
    return out


def _xcam_dba_block(E, cameras, k, alpha):
    S = E @ E.T
    ok = cameras[:, None] != cameras[None, :]
    nb = np.argsort(-np.where(ok, S, -np.inf), axis=1, kind="stable")[:, :k]
    top = np.c_[np.arange(len(E)), nb]
    w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** alpha
    w[:, 1:] *= np.take_along_axis(ok, nb, 1)  # rows with fewer than k candidates
    out = (E[top] * w[..., None]).sum(1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _derived(index, key, fn):
    """Gallery data of a matching method, computed once per loaded index (index.derived)."""
    cache = getattr(index, "derived", None)
    if cache is None:
        return fn()
    if key not in cache:
        cache[key] = fn()
    return cache[key]


def xcam_dba(Q, index, k, alpha):
    """Cosine similarity of the queries with the sightings after cross-camera DBA (xcam_dba_gallery). The augmented
    gallery depends on the whole index and on nothing else; it is computed once per loaded index."""
    G = _derived(index, ("xcam_dba", k, alpha), lambda: xcam_dba_gallery(
        index.embeddings, [s["scenario"] for s in index.sightings], [s["camera"] for s in index.sightings], k, alpha))
    return _dot(np.asarray(Q, np.float64), G).astype(np.float32)


# manifest["matching"]["method"] -> fn(Q [q, D] float32, index, **params) -> [q, N] float32; the names and parameters
# that an index may hold are index.MATCHING_PARAMS
MATCHING = {"cosine": cosine, "xcam_dba": xcam_dba}


def prepare(index):
    """Compute the gallery data of the index's matching method now (the first search would do it otherwise)."""
    score(np.ones(index.embeddings.shape[1], np.float32), index)


def _queries(query_embeddings, index):
    """Query embeddings [q, D] (or one [D]) checked against the index -> C-contiguous float32 [q, D]."""
    Q = np.asarray(query_embeddings)
    Q = Q[None] if Q.ndim == 1 else Q
    D = index.embeddings.shape[1]
    if Q.ndim != 2 or Q.shape[1] != D or not np.issubdtype(Q.dtype, np.number):
        raise ValueError(f"query embeddings must be numeric with shape [q, {D}] or [{D}], got {Q.dtype} {np.shape(query_embeddings)}")
    Q = np.ascontiguousarray(Q, np.float32)  # one memory layout: the same summation order for every batch
    if not np.isfinite(Q).all():
        raise ValueError("query embeddings contain non-finite values")
    return Q


def check_scores(scores, index):
    """The scores of one query against every sighting ([N] or [1, N], as returned by score()) -> [N]; ValueError unless
    they are N finite numbers."""
    s = np.asarray(scores)
    s = s[0] if s.ndim == 2 and s.shape[0] == 1 else s
    if s.shape != (len(index),) or not np.issubdtype(s.dtype, np.number) or not np.isfinite(s).all():
        raise ValueError(f"scores must be {len(index)} finite numbers (one per sighting), got {s.dtype} {np.shape(scores)}")
    return s


def score(query_embeddings, index):
    """Scores [q, N] (float32) of query embeddings [q, D] (or one [D]) against every sighting of the index, with the
    matching method of the index manifest."""
    Q = _queries(query_embeddings, index)
    m = index.manifest["matching"]
    if m["method"] not in MATCHING:
        raise ValueError(f"unknown matching method {m['method']!r}; available: {', '.join(MATCHING)}")
    return MATCHING[m["method"]](Q, index, **m["params"])


@dataclass
class Hit:
    rank: int            # 1-based
    score: float
    row: int             # row of the sighting in the index (sightings.json, embeddings.npy, boxes.npz)
    sighting_id: str
    scenario: str
    camera: str
    track_id: int
    start_time: float    # synchronized time (s) of the first and last frame; comparable within one scenario
    end_time: float
    first_frame: int     # 1-based frame numbers
    last_frame: int
    num_detections: int
    thumbnail: str       # absolute path of the thumbnail JPEG


@dataclass
class SearchResult:
    found: bool          # at least one hit; False is "Not found"
    hits: list           # [Hit], best first
    threshold: float | None  # the threshold applied (None: no cut)
    searched: int        # sightings searched (after the scenario and camera filters)
    matches: int         # searched sightings with a score at or above the threshold (all searched if None)
    query: np.ndarray    # query embedding [D], float32: search again (other filters or threshold) without the model

    def to_dict(self):
        """JSON-serialisable form, without the query embedding."""
        return dict(found=self.found, threshold=self.threshold, searched=self.searched, matches=self.matches,
                    hits=[asdict(h) for h in self.hits])


def _threshold(threshold, manifest):
    t = manifest["threshold"] if isinstance(threshold, str) and threshold == MANIFEST else threshold
    if t is not None and not (isinstance(t, numbers.Real) and not isinstance(t, bool) and math.isfinite(t)):
        raise ValueError(f"threshold must be a finite number, None (no cut) or {MANIFEST!r}, got {threshold!r}")
    return None if t is None else float(t)


def _names(v, what):
    """Camera names: a string or a list of strings."""
    v = [v] if isinstance(v, str) else list(v) if isinstance(v, (list, tuple, set)) else None
    if v is None or not all(isinstance(x, str) for x in v):
        raise ValueError(f"{what} must be camera names (strings), got {v!r}")
    return v


def _mask(index, scenario, cameras, exclude_cameras):
    """Boolean mask over the sightings for the filters; unknown scenario or camera names are errors."""
    known = [(c["scenario"], c["camera"]) for c in index.manifest["cameras"]]
    mask = np.ones(len(index), bool)
    if scenario is not None:
        if scenario not in index.manifest["scenarios"]:
            raise ValueError(f"scenario {scenario!r} is not in the index ({', '.join(index.manifest['scenarios'])})")
        mask &= np.array([s["scenario"] == scenario for s in index.sightings], bool)
        known = [k for k in known if k[0] == scenario]
    for names, keep in ((cameras, True), (exclude_cameras, False)):
        if names is None:
            continue
        names = set(_names(names, "cameras" if keep else "exclude_cameras"))
        unknown = sorted(names - {c for _, c in known})
        if unknown:
            raise ValueError(f"camera {', '.join(unknown)} is not in the index{f' ({scenario})' if scenario else ''}")
        mask &= np.array([(s["camera"] in names) == keep for s in index.sightings], bool)
    return mask


def search_embedding(index, vector, top_k=10, threshold=MANIFEST, scenario=None, cameras=None, exclude_cameras=None, *,
                     scores=None):
    """Rank the sightings of `index` for one query embedding [D] -> SearchResult.
    top_k: number of hits (int >= 1) or None for all. threshold: "manifest" (the index's value), a number, or None (no
    cut). scenario: only this scenario. cameras / exclude_cameras: camera names (in every scenario of the index) to keep /
    to leave out. scores: the scores of `vector` against every sighting as returned by score() ([N] or [1, N]), used
    instead of scoring again (several rankings of one query score it once); None: computed here. The result is the
    same either way when the scores are those of `vector`."""
    if top_k is not None and (not isinstance(top_k, numbers.Integral) or isinstance(top_k, bool) or top_k < 1):
        raise ValueError(f"top_k must be a positive integer or None (all), got {top_k!r}")
    v = np.asarray(vector)
    if v.ndim != 1:
        raise ValueError(f"vector must be one embedding of shape [D], got shape {v.shape}")
    t = _threshold(threshold, index.manifest)
    rows = np.flatnonzero(_mask(index, scenario, cameras, exclude_cameras))
    if scores is None:
        s = score(v, index)[0][rows]
    else:
        _queries(v, index)  # the same checks of the vector as without scores
        s = check_scores(scores, index)[rows]
    order = np.argsort(-s, kind="stable")  # best first; equal scores in row order
    rows, s = rows[order], s[order]
    matches = len(rows) if t is None else int((s.astype(np.float64) >= t).sum())  # sorted: the matches come first
    n = matches if top_k is None else min(top_k, matches)
    hits, base = [], os.path.abspath(index.path)
    for r, (row, sc) in enumerate(zip(rows[:n].tolist(), s[:n].tolist(), strict=True), 1):
        x = index.sightings[row]
        hits.append(Hit(rank=r, score=sc, row=row, sighting_id=x["sighting_id"], scenario=x["scenario"], camera=x["camera"],
                        track_id=x["track_id"], start_time=x["start_time"], end_time=x["end_time"], first_frame=x["first_frame"],
                        last_frame=x["last_frame"], num_detections=x["num_detections"], thumbnail=os.path.join(base, x["thumbnail"])))
    return SearchResult(found=bool(hits), hits=hits, threshold=t, searched=len(rows), matches=matches,
                        query=v.astype(np.float32))


def _load_embedder(manifest, checkpoint, device):
    from . import embedders  # imports torch: only when a photo is to be embedded

    return embedders.load_for_index(manifest, checkpoint, device)


def check_image(image):
    """A PIL image (EXIF orientation applied) or an H x W x 3 uint8 RGB array; anything else is an error."""
    if isinstance(image, Image.Image):
        if image.width < 1 or image.height < 1:
            raise ValueError(f"empty image of size {image.size}")
        return ImageOps.exif_transpose(image)
    a = np.asarray(image) if isinstance(image, np.ndarray) else None
    if a is None or a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or a.size == 0:
        raise ValueError(f"image must be a PIL image or an H x W x 3 uint8 RGB array, got "
                         f"{f'{a.dtype} {a.shape}' if a is not None else type(image).__name__}")
    return a


class Searcher:
    """Photo search over one index. checkpoint: the fine-tuned checkpoint for an index built with the `finetuned`
    embedder (checked by SHA-256 against the manifest). device: "auto" (CUDA if available), "cuda" or "cpu"."""

    def __init__(self, index_path, checkpoint=None, device="auto"):
        self.index = load_index(index_path)
        prepare(self.index)
        self.embedder = _load_embedder(self.index.manifest, checkpoint, device)

    @property
    def threshold(self):
        """The index's threshold (None until it is chosen)."""
        return self.index.manifest["threshold"]

    def embed(self, image):
        """Query embedding [D] of a photo (PIL image or H x W x 3 uint8 RGB array, any size)."""
        return self.embedder.embed([check_image(image)])[0]

    def search(self, image, top_k=10, threshold=MANIFEST, scenario=None, cameras=None, exclude_cameras=None):
        """Rank the sightings for a photo -> SearchResult (arguments as for search_embedding)."""
        return self.search_embedding(self.embed(image), top_k, threshold, scenario, cameras, exclude_cameras)

    def search_embedding(self, vector, top_k=10, threshold=MANIFEST, scenario=None, cameras=None, exclude_cameras=None):
        return search_embedding(self.index, vector, top_k, threshold, scenario, cameras, exclude_cameras)


@dataclass
class SightingFrame:
    frame: int           # 1-based frame number
    time: float          # synchronized time (s)
    box: tuple           # (x, y, w, h) in pixels
    image: np.ndarray    # H x W x 3 uint8 RGB, the full frame with the box drawn


def _decode(path, frames):
    """BGR frames for increasing 1-based frame numbers: short gaps are decoded through, long ones are seeked over."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    out, pos = [], 1  # pos: the frame the next read returns
    try:
        for f in frames:
            if f < pos or f - pos > SEEK_GAP:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
                pos = f
            while pos <= f:
                ok, img = cap.read() if pos == f else (cap.grab(), None)
                if not ok:
                    raise RuntimeError(f"decoding of {path} stopped before frame {f}")
                pos += 1
            out.append(img)
    finally:
        cap.release()
    return out


def sighting_frames(index, row, n=3, dataset_root=None, box_color=BOX_COLOR, frames=None):
    """n evenly spaced frames of sighting `row` (all of its frames if it has fewer), decoded from its video, with the
    sighting's box drawn -> [SightingFrame]. dataset_root: the CityFlowV2 root (default: the repository's dataset/).
    box_color: RGB of the drawn box (default red), or None for the frames without the box. frames: 1-based frame
    numbers of the sighting to decode instead of the n evenly spaced ones (for example its embedding_frames), in time
    order and without repetition in the result; each must be a frame of the sighting."""
    if not isinstance(row, numbers.Integral) or isinstance(row, bool) or not 0 <= row < len(index):
        raise ValueError(f"row must be an integer in [0, {len(index)}), got {row!r}")
    if not isinstance(n, numbers.Integral) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    s, rows = index.sightings[row], index.boxes(int(row))
    if frames is None:
        rows = crops.evenly(rows, int(n))
    else:
        if not isinstance(frames, (list, tuple, np.ndarray)) or not all(
                isinstance(f, numbers.Integral) and not isinstance(f, bool) for f in frames):
            raise ValueError(f"frames must be a list of 1-based frame numbers (integers), got {frames!r}")
        want = sorted({int(f) for f in frames})
        missing = sorted(set(want) - set(rows[:, 0].astype(int).tolist()))
        if not want or missing:
            raise ValueError(f"frames must be frames of sighting {s['sighting_id']}, got {frames!r} (not in it: {missing})")
        rows = rows[np.isin(rows[:, 0].astype(int), want)]
    root = dataset_root or config.project_path(config.DEFAULTS["paths"]["dataset"])
    cam = {(c["scenario"], c["camera"]): c for c in index.manifest["cameras"]}[(s["scenario"], s["camera"])]
    path = dataset.video_path(root, s["scenario"], s["camera"])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"video of {s['scenario']} {s['camera']} not found at {path}; set dataset_root to the "
                                f"CityFlowV2 root (AICity22_Track1_MTMC_Tracking)")
    out = []
    for r, img in zip(rows, _decode(path, [int(r[0]) for r in rows]), strict=True):
        if img.shape[:2] != (cam["height"], cam["width"]):
            raise ValueError(f"{path} has frames of {img.shape[1]} x {img.shape[0]} px, the index was built from "
                             f"{cam['width']} x {cam['height']} px; wrong dataset_root?")
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        x, y, w, h = (float(v) for v in r[1:5])
        if box_color is not None:
            cv2.rectangle(rgb, (round(x), round(y)), (round(x + w), round(y + h)), tuple(box_color),
                          max(2, round(max(rgb.shape[:2]) / 480)))
        out.append(SightingFrame(frame=int(r[0]), time=round(dataset.sync_time(int(r[0]), cam["fps"], cam["time_offset"]), 3),
                                 box=(x, y, w, h), image=rgb))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="index directory")
    ap.add_argument("--image", required=True, help="query photo (any format PIL reads)")
    ap.add_argument("--top-k", default="10", help="number of hits, or 'all' (default 10)")
    ap.add_argument("--threshold", default=MANIFEST, help="a number, 'none' (no cut) or 'manifest' (default: the index's value)")
    ap.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint (indexes built with the finetuned embedder)")
    ap.add_argument("--device", default="auto", help="auto (default), cuda or cpu")
    ap.add_argument("--scenario", default=None, help="only this scenario")
    ap.add_argument("--cameras", nargs="+", default=None, help="only these cameras")
    ap.add_argument("--exclude-cameras", nargs="+", default=None, help="leave out these cameras")
    args = ap.parse_args(argv)
    t = args.threshold.lower()
    try:
        top_k = None if args.top_k == "all" else int(args.top_k)
        threshold = None if t == "none" else MANIFEST if t == MANIFEST else float(t)
    except ValueError:
        ap.error("--top-k must be a positive integer or 'all', --threshold a number, 'none' or 'manifest'")
    if (top_k is not None and top_k < 1) or (isinstance(threshold, float) and not math.isfinite(threshold)):
        ap.error("--top-k must be a positive integer or 'all', --threshold a finite number, 'none' or 'manifest'")
    with Image.open(args.image) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    s = Searcher(args.index, args.checkpoint, args.device)
    res = s.search(image, top_k, threshold, args.scenario, args.cameras, args.exclude_cameras)
    out = dict(index=os.path.abspath(args.index), image=os.path.abspath(args.image), **res.to_dict())
    for h in out["hits"]:
        h["score"] = round(h["score"], 6)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
