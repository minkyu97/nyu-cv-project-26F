"""Linking: every sighting of an index is assigned to a group, a set of sightings of one scenario that is taken to be one
vehicle (its fragments in one camera as well as its sightings in other cameras). The linking is query-independent and
deterministic: it uses the sighting embeddings and the synchronized times, never a model. It is stored in the index as
an optional addition (groups.json and the manifest's `linking` entry, see index.py); suggest.py uses it at query time.

  link(index, method, threshold, k=None, gate=None)                group id per sighting row, int64 [N]
  write_linking(path, groups, method, threshold, k, gate, group_score)   groups.json + manifest["linking"]
  remove_linking(path)

Similarity between two sightings: the dot product of their L2-normalised embeddings (cosine).
Methods (METHODS), each run per scenario:
  components   connected components of the graph whose edges join sightings with similarity >= threshold. Edges are
               taken in decreasing similarity (ties: lower rows first); an edge whose two groups conflict is skipped.
               Without conflicts this is exactly the connected components (single linkage cut at the threshold).
  average      average-linkage agglomerative clustering: repeatedly merge the two groups with the highest mean pairwise
               similarity, among the pairs that do not conflict and that the gate connects, while that mean is
               >= threshold.
  mutual_knn   as components, on the edges between mutual k nearest neighbours with similarity >= threshold; the
               neighbours of a sighting are its k most similar sightings among those it may be linked to (no conflict,
               allowed by the gate).
Constraint (always on): two sightings of the same camera whose frame ranges overlap (equivalently, whose synchronized time
ranges overlap) are different vehicles and never share a group. Two groups conflict if any of their pairs does.
Time gate (GATES): decides which pairs of sightings may be linked directly. components and mutual_knn use only the edges
the gate allows; average merges two groups only if the gate allows at least one pair between them. A gate is an object
with `name`, `params` (JSON-serialisable) and `allowed(sightings) -> bool [n, n]` (symmetric) for the sighting records of
one scenario, so that another gate (as `range`, on camera-pair travel times) is added as one class in GATES and its name
in index.LINK_GATES.
  none      every pair
  max_gap   pairs whose synchronized time ranges are at most `seconds` apart (0 when they overlap). A group may span longer
            than `seconds` through a chain of links, but its sightings in time order never leave a gap above `seconds`.
  range     camera-pair travel-time range of `experiments/travel_time` (table: range_prior.py): sightings of cameras A != B
            whose pair has a learned range [lo, hi] when centre(B) - centre(A) lies in the range widened by
            margin_seconds + margin_fraction * (hi - lo) (directed=False: in either direction); other pairs, also two
            sightings of one camera, when their time ranges are at most the table's window_seconds apart.

  uv run python -m vehicle_search.link --index cache/indexes/s05_default --method components --threshold 0.6
  uv run python -m vehicle_search.link --index cache/indexes/s05_default --remove
"""
import argparse
import datetime
import inspect
import json
import math
import numbers
import os
import time

import numpy as np

from . import cache, index as index_mod
from .index import load_index


# ── time gates ──────────────────────────────────────────────────────────────────────────────────────────────────
class NoGate:
    """Every pair of sightings may be linked."""
    name = "none"

    def __init__(self):
        self.params = {}

    def allowed(self, sightings):
        n = len(sightings)
        return np.ones((n, n), bool)


class MaxGapGate:
    """Pairs whose synchronized time ranges are at most `seconds` apart (gap 0 when they overlap)."""
    name = "max_gap"

    def __init__(self, seconds):
        if not isinstance(seconds, numbers.Real) or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"max_gap: seconds must be a finite number >= 0, got {seconds!r}")
        self.seconds = float(seconds)
        self.params = dict(seconds=self.seconds)

    def allowed(self, sightings):
        return time_gaps(sightings) <= self.seconds


RANGE_FIELDS = ("window_seconds", "margin_seconds", "margin_fraction", "ranges")  # what RangeGate reads of a table


def _finite(x, name, low=None):
    if not isinstance(x, numbers.Real) or isinstance(x, bool) or not math.isfinite(x) or (low is not None and x < low):
        raise ValueError(f"range: {name} must be a finite number{'' if low is None else f' >= {low}'}, got {x!r}")
    return float(x)


def check_range_table(table):
    """The fields of a Range prior table (range_prior.py) that RangeGate reads, validated -> a normalised copy. The ranges
    must be mirrored as learned: the range of (B, A) is the negated range of (A, B), so that the gate is symmetric."""
    if not isinstance(table, dict) or any(k not in table for k in RANGE_FIELDS):
        raise ValueError(f"range: the table must be an object with {', '.join(RANGE_FIELDS)}")
    out = dict(window_seconds=_finite(table["window_seconds"], "window_seconds", 0),
               margin_seconds=_finite(table["margin_seconds"], "margin_seconds", 0),
               margin_fraction=_finite(table["margin_fraction"], "margin_fraction", 0), ranges={})
    if not isinstance(table["ranges"], dict):
        raise ValueError("range: ranges must be an object {camera A: {camera B: [lo, hi]}}")
    for a, row in table["ranges"].items():
        if not isinstance(row, dict):
            raise ValueError(f"range: ranges[{a!r}] must be an object {{camera B: [lo, hi]}}")
        for b, r in row.items():
            if a == b or not isinstance(r, (list, tuple)) or len(r) != 2:
                raise ValueError(f"range: ranges[{a!r}][{b!r}] must be [lo, hi] for two different cameras, got {r!r}")
            lo, hi = _finite(r[0], f"ranges[{a!r}][{b!r}][0]"), _finite(r[1], f"ranges[{a!r}][{b!r}][1]")
            if lo > hi:
                raise ValueError(f"range: ranges[{a!r}][{b!r}] has lo > hi ({lo} > {hi})")
            out["ranges"].setdefault(a, {})[b] = [lo, hi]
    for a, row in out["ranges"].items():
        for b, (lo, hi) in row.items():
            if out["ranges"].get(b, {}).get(a) != [-hi, -lo]:
                raise ValueError(f"range: ranges[{b!r}][{a!r}] must be the negated range of ranges[{a!r}][{b!r}], [{-hi}, {-lo}]")
    return out


class RangeGate:
    """Camera-pair travel-time range (`experiments/travel_time`; table: range_prior.py). Sightings i and j of cameras A != B
    whose ordered pair has a learned range [lo, hi] may be linked when the travel time centre(j) - centre(i) lies in
    [lo - m, hi + m], m = margin_seconds + margin_fraction * (hi - lo); directed=False also allows the opposite direction
    of travel (centre(i) - centre(j) in that interval). Other pairs (cameras without a learned range, and two sightings of
    one camera) may be linked when their time ranges are at most window_seconds apart (0 when they overlap)."""
    name = "range"

    def __init__(self, table, directed=True):
        if not isinstance(directed, bool):
            raise ValueError(f"range: directed must be true or false, got {directed!r}")
        self.table, self.directed = check_range_table(table), directed
        self.params = dict(table=self.table, directed=directed)

    def allowed(self, sightings):
        t = self.table
        cam = np.array([x["camera"] for x in sightings])
        c = (np.array([x["start_time"] for x in sightings], np.float64) + np.array([x["end_time"] for x in sightings], np.float64)) / 2
        d = c[None, :] - c[:, None]  # travel time from the sighting of the row to that of the column
        ok = time_gaps(sightings) <= t["window_seconds"]
        for a, row in t["ranges"].items():
            ia = np.flatnonzero(cam == a)
            for b, (lo, hi) in row.items():
                ib = np.flatnonzero(cam == b)
                if len(ia) and len(ib):
                    m = t["margin_seconds"] + t["margin_fraction"] * (hi - lo)
                    sub = d[np.ix_(ia, ib)]
                    inside = (sub >= lo - m) & (sub <= hi + m)
                    if not self.directed:
                        inside |= (-sub >= lo - m) & (-sub <= hi + m)
                    ok[np.ix_(ia, ib)] = inside
        return ok


GATES = {g.name: g for g in (NoGate, MaxGapGate, RangeGate)}  # name -> class; constructor keywords = params


def make_gate(spec=None):
    """A gate from None (no gate), a gate object, or {"name": ..., "params": {...}} as stored in the manifest."""
    if spec is None:
        return NoGate()
    if hasattr(spec, "allowed"):
        return spec
    if not isinstance(spec, dict) or spec.get("name") not in GATES or not isinstance(spec.get("params", {}), dict):
        raise ValueError(f"unknown time gate {spec!r}; available: {', '.join(GATES)}")
    cls, params = GATES[spec["name"]], spec.get("params", {})
    try:
        return cls(**params)
    except TypeError as e:  # wrong or missing parameter names
        raise ValueError(f"time gate {spec['name']!r} takes the parameters of {cls.__name__}{inspect.signature(cls)}, "
                         f"got {params!r} ({e})") from None


def time_gaps(sightings):
    """[n, n] gap in seconds between the synchronized time ranges of the sightings (0 when they overlap)."""
    s = np.array([x["start_time"] for x in sightings], np.float64)
    e = np.array([x["end_time"] for x in sightings], np.float64)
    return np.maximum(0.0, np.maximum(s[:, None], s[None]) - np.minimum(e[:, None], e[None]))


def conflicts(sightings):
    """[n, n] True where two sightings are of the same camera and their frame ranges overlap (never one vehicle)."""
    cam = np.array([x["camera"] for x in sightings])
    f0 = np.array([x["first_frame"] for x in sightings])
    f1 = np.array([x["last_frame"] for x in sightings])
    c = (cam[:, None] == cam[None]) & (f0[:, None] <= f1[None]) & (f0[None] <= f1[:, None])
    np.fill_diagonal(c, False)
    return c


# ── methods ─────────────────────────────────────────────────────────────────────────────────────────────────────
def similarities(E):
    """Cosine similarities [n, n] of unit-length rows, float64, exactly symmetric (np.einsum: no BLAS, fixed order)."""
    E = np.ascontiguousarray(E, np.float64)
    return np.einsum("id,jd->ij", E, E)


def _union_edges(n, S, edges, conf):
    """Join sightings along the edges (i, j), in decreasing similarity, skipping an edge whose groups conflict.
    -> root per sighting."""
    i, j = edges
    order = np.lexsort((j, i, -S[i, j]))  # decreasing similarity, ties: lower rows first
    parent = np.arange(n)
    members = {r: [r] for r in range(n)}
    cv = conf.copy()  # cv[root]: the sightings that conflict with some member of the root's group

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(i[order].tolist(), j[order].tolist()):
        ra, rb = find(a), find(b)
        if ra == rb or cv[ra, members[rb]].any():
            continue
        if rb < ra:
            ra, rb = rb, ra
        parent[rb] = ra
        members[ra] += members.pop(rb)
        cv[ra] |= cv[rb]
    return np.array([find(x) for x in range(n)])


def _components(S, conf, allow, threshold, k=None):
    iu = np.triu_indices(len(S), 1)
    keep = (S[iu] >= threshold) & allow[iu] & ~conf[iu]
    return _union_edges(len(S), S, (iu[0][keep], iu[1][keep]), conf)


def _mutual_knn(S, conf, allow, threshold, k):
    n = len(S)
    cand = allow & ~conf
    np.fill_diagonal(cand, False)
    nn = np.zeros((n, n), bool)
    for x in range(n):
        c = np.flatnonzero(cand[x])
        if len(c):
            nn[x, c[np.lexsort((c, -S[x, c]))[:k]]] = True  # the k most similar, ties: lower rows first
    mutual = nn & nn.T
    iu = np.triu_indices(n, 1)
    keep = mutual[iu] & (S[iu] >= threshold)
    return _union_edges(n, S, (iu[0][keep], iu[1][keep]), conf)


def _average(S, conf, allow, threshold, k=None):
    """Groups are kept under their lowest row; M[a, b] (a < b, both alive) is the mean similarity of groups a and b, or
    -inf if they may not be merged."""
    n = len(S)
    total, size = S.copy(), np.ones(n)  # sum of the pairwise similarities between two groups; group sizes
    conf, conn = conf.copy(), allow.copy()  # any conflicting / any gate-allowed pair between two groups
    alive = np.ones(n, bool)
    M = np.where(conf | ~conn, -np.inf, S)
    M[np.tril_indices(n)] = -np.inf
    root = np.arange(n)
    while True:
        a, b = divmod(int(np.argmax(M)), n)  # first maximum in row-major order: deterministic
        if not M[a, b] >= threshold:  # also stops on -inf (nothing left to merge)
            break
        root[root == b] = a
        alive[b] = False
        size[a] += size[b]
        total[a] += total[b]
        conf[a] |= conf[b]
        conn[a] |= conn[b]
        for X in (total, conf, conn):  # keep the matrices symmetric
            X[:, a] = X[a]
        M[b], M[:, b] = -np.inf, -np.inf
        row = np.where(conf[a] | ~conn[a] | ~alive, -np.inf, total[a] / (size[a] * size))
        row[a] = -np.inf
        M[a, a + 1:] = row[a + 1:]
        M[:a, a] = row[:a]
    return root


METHODS = {"components": _components, "average": _average, "mutual_knn": _mutual_knn}


def check_params(method, threshold, k=None):
    if method not in METHODS:
        raise ValueError(f"unknown linking method {method!r}; available: {', '.join(METHODS)}")
    if not isinstance(threshold, numbers.Real) or isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    if method == "mutual_knn":
        if not isinstance(k, numbers.Integral) or isinstance(k, bool) or k < 1:
            raise ValueError(f"mutual_knn needs k, a positive integer, got {k!r}")
    elif k is not None:
        raise ValueError(f"k applies to mutual_knn only, not to {method}")


def link(index, method, threshold, k=None, gate=None):
    """Group id of every sighting row of `index` (int64 [N]). Groups never span two scenarios; group ids are numbered
    0, 1, ... in the order of their first row. gate: None (no gate), a gate object or a {"name", "params"} dict."""
    check_params(method, threshold, k)
    gate = make_gate(gate)
    groups = np.full(len(index), -1, np.int64)
    scen = np.array([s["scenario"] for s in index.sightings])
    for sc in dict.fromkeys(scen.tolist()):  # scenarios in row order
        rows = np.flatnonzero(scen == sc)
        recs = [index.sightings[r] for r in rows]
        allow = np.asarray(gate.allowed(recs), bool)
        if allow.shape != (len(rows), len(rows)) or not np.array_equal(allow, allow.T):
            raise ValueError(f"gate {gate.name} must return a symmetric boolean matrix of shape {(len(rows), len(rows))}")
        root = METHODS[method](similarities(index.embeddings[rows]), conflicts(recs), allow, float(threshold), k)
        groups[rows] = rows[root]  # provisional id: a row of the group; renumbered below
    _, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inv.ravel()]


# ── storage ─────────────────────────────────────────────────────────────────────────────────────────────────────
def linking_entry(method, threshold, k, gate, group_score, n_groups):
    """The manifest's `linking` entry (also stored in groups.json)."""
    gate = make_gate(gate)
    params = dict(threshold=float(threshold)) if k is None else dict(threshold=float(threshold), k=int(k))
    return dict(method=method, params=params, similarity="cosine", gate=dict(name=gate.name, params=dict(gate.params)),
                group_score=group_score, groups=int(n_groups),
                created_utc=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))


def check_storable_gate(gate):
    """A gate can be stored only if load_index() accepts it: its name in index.LINK_GATES, JSON-serialisable params, and
    make_gate() rebuilding it from the stored entry. Checked before anything is written, so that a custom gate object
    (accepted by link()) cannot leave an index that no longer loads."""
    g = make_gate(gate)
    if g.name not in index_mod.LINK_GATES:
        raise ValueError(f"gate {g.name!r} cannot be stored in an index (load_index accepts {', '.join(index_mod.LINK_GATES)}); "
                         "add its class to GATES and its name to index.LINK_GATES")
    try:
        params = json.loads(json.dumps(dict(g.params)))
    except (TypeError, ValueError) as e:
        raise ValueError(f"gate {g.name!r} has parameters that cannot be stored as JSON: {e}") from None
    make_gate(dict(name=g.name, params=params))


def write_linking(path, groups, method, threshold, k=None, gate=None, group_score="max"):
    """Store the groups of `link()` in the index at `path`: groups.json first, then the manifest (the manifest entry makes
    the addition visible; a groups.json that does not match it is rejected by load_index). Replaces an earlier linking,
    also one that does not validate. -> the reloaded Index."""
    check_params(method, threshold, k)
    if group_score not in index_mod.GROUP_SCORES:
        raise ValueError(f"unknown group score {group_score!r}; available: {', '.join(index_mod.GROUP_SCORES)}")
    check_storable_gate(gate)
    idx = load_index(path, linking=False)  # an earlier linking may be broken (interrupted write)
    g = np.asarray(groups)
    if g.shape != (len(idx),) or not np.issubdtype(g.dtype, np.integer):
        raise ValueError(f"groups must be integers of shape ({len(idx)},), got {g.dtype} {g.shape}")
    if len(g) and (g.min() < 0 or len(np.unique(g)) != g.max() + 1):
        raise ValueError("group ids must be 0, 1, ..., G - 1 without gaps")
    for x in np.unique(g):
        m = [idx.sightings[r] for r in np.flatnonzero(g == x)]
        if len({s["scenario"] for s in m}) > 1:
            raise ValueError(f"group {x} holds sightings of two scenarios")
        c = np.argwhere(conflicts(m))
        if len(c):
            raise ValueError(f"group {x} holds two sightings of one camera whose frame ranges overlap "
                             f"({m[c[0][0]]['sighting_id']}, {m[c[0][1]]['sighting_id']})")
    entry = linking_entry(method, threshold, k, gate, group_score, len(np.unique(g)))
    manifest = dict(idx.manifest, linking=entry)
    cache.write_json(os.path.join(path, index_mod.GROUPS_FILE),
                     dict(linking=entry, groups={s["sighting_id"]: int(x) for s, x in zip(idx.sightings, g.tolist())}), indent=None)
    cache.write_json(os.path.join(path, "manifest.json"), manifest)
    return load_index(path)


def remove_linking(path):
    """Remove the linking of an index (manifest entry first, then groups.json), also one that does not validate.
    -> the reloaded Index."""
    idx = load_index(path, linking=False)  # an earlier linking may be broken (interrupted write)
    if "linking" in idx.manifest:
        cache.write_json(os.path.join(path, "manifest.json"), {k: v for k, v in idx.manifest.items() if k != "linking"})
    f = os.path.join(path, index_mod.GROUPS_FILE)
    if os.path.exists(f):
        os.remove(f)
    return load_index(path)


def summary(index):
    """Counts of the stored linking: groups, sizes, cameras per group."""
    g = index.groups
    if g is None:
        return None
    if len(g) == 0:
        return dict(sightings=0, groups=0, singletons=0, largest=0, sightings_per_group_mean=0.0, groups_with_several_cameras=0)
    _, size = np.unique(g, return_counts=True)
    cams = [len({index.sightings[r]["camera"] for r in np.flatnonzero(g == x)}) for x in range(int(g.max()) + 1)]
    return dict(sightings=len(g), groups=int(len(size)), singletons=int((size == 1).sum()), largest=int(size.max()),
                sightings_per_group_mean=float(size.mean()), groups_with_several_cameras=int(sum(c > 1 for c in cams)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--index", required=True, help="index directory; the linking is written into it")
    ap.add_argument("--method", choices=list(METHODS), default="components")
    ap.add_argument("--threshold", type=float, default=None, help="similarity threshold (required unless --remove)")
    ap.add_argument("--k", type=int, default=None, help="neighbours of mutual_knn")
    ap.add_argument("--max-gap", type=float, default=None, help="time gate: largest gap (s) between directly linked sightings")
    ap.add_argument("--group-score", choices=list(index_mod.GROUP_SCORES), default="max", help="ranking of suggestions (default max)")
    ap.add_argument("--remove", action="store_true", help="remove the linking from the index")
    args = ap.parse_args(argv)
    if args.remove:
        remove_linking(args.index)
        print(json.dumps(dict(index=os.path.abspath(args.index), linking=None)))
        return
    if args.threshold is None:
        ap.error("--threshold is required")
    gate = None if args.max_gap is None else dict(name="max_gap", params=dict(seconds=args.max_gap))
    try:
        check_params(args.method, args.threshold, args.k)
        make_gate(gate)
    except ValueError as e:
        ap.error(str(e))
    t0 = time.time()
    idx = load_index(args.index, linking=False)
    groups = link(idx, args.method, args.threshold, args.k, gate)
    secs = time.time() - t0
    idx = write_linking(args.index, groups, args.method, args.threshold, args.k, gate, args.group_score)
    print(json.dumps(dict(index=os.path.abspath(args.index), linking=idx.manifest["linking"], summary=summary(idx),
                          seconds=round(secs, 3)), indent=1))


if __name__ == "__main__":
    main()
