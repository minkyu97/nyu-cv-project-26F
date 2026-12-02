"""State of one browser session of the demo and its transitions, without Gradio and without a model.

A session holds the searched photos (queries), the ranking of the current query under the search options, the selected
and the rejected sightings of that query, and the confirmed sightings of all queries in confirmation order (the input of
the Timeline tab). Every ranking is computed by vehicle_search.search.search_embedding from the stored query embedding,
so a change of the options never embeds the photo again.

  search(s, index, embedding, photo, options, thumb)  a new query: rank its sightings, select the best one
  set_options(s, index, options)                      re-rank the current query under new options
  select(s, sid), confirm(s, sid), reject(s, index, sid), clear(s)
  view(s)                                             "empty", "results" or "not_found"

A transition that ranks (search, set_options, reject) computes the ranking first and changes the session only when it
succeeds; a ValueError (a camera or scenario the index does not have) leaves the session as it was.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from vehicle_search.search import search_embedding

CLOSEST = 3  # "Not found": number of closest sightings listed below the threshold
ALL_CAMERAS = "All cameras"  # choice of the camera filter that stands for no filter


@dataclass(frozen=True)
class Options:
    scenario: str | None = None   # None: every scenario of the index
    cameras: tuple = ()           # camera names; empty: all cameras
    top_k: int = 10               # number of candidates listed
    threshold: float = 0.0        # matching threshold; 0 means no cut

    @property
    def cut(self):
        """The threshold passed to the search: None (no cut) for 0."""
        return float(self.threshold) if self.threshold > 0 else None


@dataclass
class Query:
    id: int                          # 1-based, in search order within the session
    thumb: str | None = None         # small thumbnail of the photo (data URI), kept for the Timeline
    embedding: np.ndarray | None = None  # [D] float32; kept for the current query only (re-ranking)
    photo: str | None = None         # the photo as searched (data URI); for the current query only (comparison)


@dataclass(frozen=True)
class Confirmation:
    sighting_id: str
    query: int               # Query.id of the search in which the sighting was confirmed


@dataclass
class Session:
    options: Options = field(default_factory=Options)
    queries: list = field(default_factory=list)    # every searched photo [Query], in search order
    current: Query | None = None                   # the query whose results are shown; None: empty state
    result: object = None                          # SearchResult of `current`: listed hits only (rejected ones removed)
    closest: list = field(default_factory=list)    # "Not found": the best sightings without a cut [Hit]
    selected: str | None = None                    # sighting id shown in the detail
    rejected: list = field(default_factory=list)   # sighting ids rejected for the current query
    confirmed: list = field(default_factory=list)  # [Confirmation] in confirmation order, all queries
    frames: tuple | None = None                    # (sighting id, supporting frames) of the selected sighting (app cache)
    clears: int = 0                                # number of clears: a search clicked before a clear is not applied after it


def camera_choice(value, previous):
    """Selection of the camera filter after a user edit -> (value to show, Options.cameras). "All cameras" and single
    cameras exclude each other: picking a camera drops "All cameras", picking "All cameras" (or removing the last
    camera) drops the cameras. previous: Options.cameras before the edit."""
    cams = [c for c in value or [] if c != ALL_CAMERAS]
    if not cams or (ALL_CAMERAS in (value or []) and previous):
        return [ALL_CAMERAS], ()
    return cams, tuple(cams)


def _without(hits, rejected, n):
    return [h for h in hits if h.sighting_id not in rejected][:n]


def _ranking(index, embedding, options, rejected):
    """(result, closest) of a query under the options, the rejected sightings left out and the next ones moved up.
    Raises ValueError for filters the index does not have; nothing of the session is changed here."""
    kw = dict(scenario=options.scenario, cameras=list(options.cameras) or None)
    res = search_embedding(index, embedding, top_k=options.top_k + len(rejected), threshold=options.cut, **kw)
    closest = [] if res.found else _without(
        search_embedding(index, embedding, top_k=CLOSEST + len(rejected), threshold=None, **kw).hits, rejected, CLOSEST)
    return replace(res, hits=_without(res.hits, rejected, options.top_k)), closest


def _commit(s, ranking):
    """Store a ranking; the selection is kept if its sighting is still listed and moves to the first one otherwise."""
    s.result, s.closest = ranking
    ids = listed(s)
    if s.selected not in ids:
        s.selected = ids[0] if ids else None


def _retire(q):
    """An earlier query keeps only what the Timeline needs: its id and thumbnail."""
    if q is not None:
        q.embedding = q.photo = None


def listed(s):
    """Sighting ids of the listed candidates, best first."""
    return [h.sighting_id for h in s.result.hits] if s.result is not None else []


def hit(s, sid):
    return next((h for h in s.result.hits if h.sighting_id == sid), None) if s.result is not None else None


def selected_hit(s):
    return hit(s, s.selected) if s.selected else None


def is_confirmed(s, sid):
    return s.current is not None and Confirmation(sid, s.current.id) in s.confirmed


def view(s):
    if s.current is None:
        return "empty"
    return "results" if s.result.found else "not_found"


def search(s, index, embedding, photo, options, thumb=None):
    """A new query with its photo and thumbnail (data URIs) and the options of the search; confirmed sightings of
    earlier queries stay, earlier queries keep only their id and thumbnail."""
    v = np.asarray(embedding, np.float32)
    ranking = _ranking(index, v, options, [])
    _retire(s.current)
    s.current = Query(id=len(s.queries) + 1, thumb=thumb, embedding=v, photo=photo)
    s.queries.append(s.current)
    s.options, s.rejected, s.selected = options, [], None
    _commit(s, ranking)
    return s


def set_options(s, index, options):
    if s.current is not None:
        _commit(s, _ranking(index, s.current.embedding, options, s.rejected))
    s.options = options
    return s


def select(s, sid):
    if sid in listed(s):
        s.selected = sid
    return s


def confirm(s, sid):
    """Mark a listed sighting as a match of the current query (once)."""
    if sid in listed(s) and not is_confirmed(s, sid):
        s.confirmed.append(Confirmation(sid, s.current.id))
    return s


def reject(s, index, sid):
    """Take a listed sighting out of the list of the current query (and out of the confirmed ones); the selection moves
    to the candidate that takes its place."""
    ids = listed(s)
    if sid not in ids:
        return s
    pos, was_selected, rejected = ids.index(sid), s.selected == sid, [*s.rejected, sid]
    ranking = _ranking(index, s.current.embedding, s.options, rejected)
    s.rejected = rejected
    s.confirmed = [c for c in s.confirmed if c != Confirmation(sid, s.current.id)]
    _commit(s, ranking)
    ids = listed(s)
    if was_selected and ids:
        s.selected = ids[min(pos, len(ids) - 1)]
    return s


def clear(s):
    """Back to the empty state; the options, the queries (id and thumbnail) and the confirmed sightings stay."""
    _retire(s.current)
    s.current, s.result, s.closest, s.selected, s.rejected, s.frames = None, None, [], None, [], None
    s.clears += 1
    return s
