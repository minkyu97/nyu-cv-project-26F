"""Suggested timelines: for one query, the groups of a linked index (link.py) ranked by a group score, each with what a
timeline card shows. Query time only: no model, no torch; the input is the query's scores against all sightings.

  suggest(index, scores, top_k=3, threshold="manifest", scenario=None, cameras=None, exclude_cameras=None, group_score="manifest",
          exclude=None)
  suggest_embedding(index, vector, ...)          the same from a query embedding (scores = search.score(vector, index))

Filters: as in search.search_embedding, and `exclude`, sighting ids to leave out (for example the sightings a user rejected
for the query). A sighting outside the scenario and camera filters or in `exclude` is not searched; it is left out of its
group, and a group without a searched sighting is not suggested. The group score and every value of a suggestion are
computed over the group's searched sightings.
Threshold (same argument as search_embedding: "manifest", a number, or None for no cut): a group is suggested if at least
one of its searched sightings scores at or above the threshold, and then all its searched sightings are shown, including
those below it (the linking vouches for them). Without `exclude` there is therefore a suggestion exactly when
search_embedding with the same filters and threshold finds at least one hit; with `exclude` (which search_embedding does
not have), exactly when it finds a hit that is not excluded. With no cut, every group with a searched sighting is a
candidate.
Group scores (GROUP_SCORES), over the scores of the group's searched sightings: max, mean, top3_mean (mean of the three
highest, or of all when there are fewer). Ranking: decreasing group score; ties by the search rank of the group's best
sighting, so that the order is deterministic. "manifest" takes the group score stored with the linking.
Hit.rank of a suggested sighting: its rank among the searched sightings in the search without a cut. Without `exclude`
this is its rank in search_embedding with the same filters and threshold=None; with `exclude` the excluded sightings are
not counted, so the rank can be lower than there (search_embedding ranks them too).
"""
import numbers
import os
from dataclasses import asdict, dataclass

import numpy as np

from .search import MANIFEST, Hit, _mask, _threshold, score


def _top3_mean(x):
    return float(np.sort(x)[-3:].mean())


GROUP_SCORES = {"max": lambda x: float(x.max()), "mean": lambda x: float(x.mean()), "top3_mean": _top3_mean}


@dataclass
class Suggestion:
    rank: int                # 1-based
    group: int               # group id of the linking (groups.json)
    score: float             # group score that ranked the suggestion
    mean_similarity: float   # mean score of its sightings against the query
    scenario: str
    sightings: list          # [Hit] in time order (start time, end time, row); Hit.rank = rank among the searched
                             # sightings in the search without cut (excluded sightings not counted)
    camera_path: list        # cameras in time order, consecutive repeats merged: ["c026", "c027", "c028"]
    num_sightings: int
    num_cameras: int
    start_time: float        # synchronized time (s) of its earliest start and latest end
    end_time: float

    @property
    def rows(self):
        return [h.row for h in self.sightings]


@dataclass
class SuggestionResult:
    found: bool              # at least one suggestion
    suggestions: list        # [Suggestion], best first
    threshold: float | None  # the threshold applied (None: no cut)
    group_score: str         # the group score that ranked the suggestions
    searched: int            # sightings searched (after the scenario and camera filters)
    candidates: int          # groups that could be suggested (may exceed len(suggestions) when top_k is smaller)

    def to_dict(self):
        return dict(found=self.found, threshold=self.threshold, group_score=self.group_score, searched=self.searched,
                    candidates=self.candidates, suggestions=[asdict(s) for s in self.suggestions])


def _group_score(group_score, manifest):
    if isinstance(group_score, str) and group_score == MANIFEST:
        if not isinstance(manifest.get("linking"), dict):
            raise ValueError(f"the index manifest has no linking entry to take the group score from; pass group_score "
                             f"({', '.join(GROUP_SCORES)}) explicitly")
        group_score = manifest["linking"]["group_score"]
    g = group_score
    if g not in GROUP_SCORES:
        raise ValueError(f"group_score must be one of {', '.join(GROUP_SCORES)} or {MANIFEST!r}, got {group_score!r}")
    return g


def _excluded(index, exclude):
    """Boolean mask over the sightings: False for the sighting ids in `exclude` (a string or a collection of strings, or
    None); ids that are not in the index are errors."""
    keep = np.ones(len(index), bool)
    if exclude is None:
        return keep
    ids = [exclude] if isinstance(exclude, str) else list(exclude) if isinstance(exclude, (list, tuple, set, frozenset)) else None
    if ids is None or not all(isinstance(x, str) for x in ids):
        raise ValueError(f"exclude must be sighting ids (strings), got {exclude!r}")
    if ids:
        row = {x["sighting_id"]: r for r, x in enumerate(index.sightings)}
        unknown = sorted(set(ids) - set(row))
        if unknown:
            raise ValueError(f"sighting {', '.join(unknown)} is not in the index")
        keep[[row[x] for x in ids]] = False
    return keep


def suggest(index, scores, top_k=3, threshold=MANIFEST, scenario=None, cameras=None, exclude_cameras=None, group_score=MANIFEST,
            exclude=None):
    """Up to top_k suggested timelines of one query -> SuggestionResult. scores: the query's scores against every sighting
    ([N] or [1, N], as returned by search.score). Other arguments as for search.search_embedding; group_score: a name of
    GROUP_SCORES or "manifest" (the one stored with the linking); exclude: sighting ids left out like the sightings outside
    the filters (None: none)."""
    if index.groups is None:
        raise ValueError(f"index {index.path} has no linking; run python -m vehicle_search.link on it first")
    if top_k is not None and (not isinstance(top_k, numbers.Integral) or isinstance(top_k, bool) or top_k < 1):
        raise ValueError(f"top_k must be a positive integer or None (all), got {top_k!r}")
    s = np.asarray(scores)
    s = s[0] if s.ndim == 2 and s.shape[0] == 1 else s
    if s.shape != (len(index),) or not np.issubdtype(s.dtype, np.number) or not np.isfinite(s).all():
        raise ValueError(f"scores must be {len(index)} finite numbers (one per sighting), got {s.dtype} {np.shape(scores)}")
    t = _threshold(threshold, index.manifest)
    gs = _group_score(group_score, index.manifest)
    rows = np.flatnonzero(_mask(index, scenario, cameras, exclude_cameras) & _excluded(index, exclude))
    order = rows[np.argsort(-s[rows], kind="stable")]  # the ranking of search_embedding: equal scores in row order
    rank = np.empty(len(index), np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    members = {}
    for r in order.tolist():  # groups in the order of their best searched sighting
        members.setdefault(int(index.groups[r]), []).append(r)
    cands = []
    for g, m in members.items():
        x = s[m].astype(np.float64)
        if t is None or x.max() >= t:
            cands.append((-GROUP_SCORES[gs](x), int(rank[m[0]]), g, m))
    cands.sort(key=lambda c: c[:2])
    out = []
    for i, (neg, _, g, m) in enumerate(cands[:top_k] if top_k is not None else cands, 1):
        recs = sorted(m, key=lambda r: (index.sightings[r]["start_time"], index.sightings[r]["end_time"], r))
        hits = [_hit(index, r, int(rank[r]), float(s[r])) for r in recs]
        path = [h.camera for j, h in enumerate(hits) if j == 0 or h.camera != hits[j - 1].camera]
        out.append(Suggestion(rank=i, group=g, score=-neg, mean_similarity=float(np.mean(s[m].astype(np.float64))),
                              scenario=hits[0].scenario, sightings=hits, camera_path=path, num_sightings=len(hits),
                              num_cameras=len({h.camera for h in hits}), start_time=min(h.start_time for h in hits),
                              end_time=max(h.end_time for h in hits)))
    return SuggestionResult(found=bool(out), suggestions=out, threshold=t, group_score=gs, searched=len(rows), candidates=len(cands))


def suggest_embedding(index, vector, top_k=3, threshold=MANIFEST, scenario=None, cameras=None, exclude_cameras=None,
                      group_score=MANIFEST, exclude=None):
    """suggest() for a query embedding [D]: its scores are computed with search.score (the matching method of the index)."""
    v = np.asarray(vector)
    if v.ndim != 1:
        raise ValueError(f"vector must be one embedding of shape [D], got shape {v.shape}")
    return suggest(index, score(v, index)[0], top_k, threshold, scenario, cameras, exclude_cameras, group_score, exclude)


def _hit(index, row, rank, sc):
    x = index.sightings[row]
    return Hit(rank=rank, score=sc, row=row, sighting_id=x["sighting_id"], scenario=x["scenario"], camera=x["camera"],
               track_id=x["track_id"], start_time=x["start_time"], end_time=x["end_time"], first_frame=x["first_frame"],
               last_frame=x["last_frame"], num_detections=x["num_detections"],
               thumbnail=os.path.join(os.path.abspath(index.path), x["thumbnail"]))

