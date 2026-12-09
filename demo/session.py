"""State of one browser session of the demo and its transitions, without Gradio and without a model.

A session holds the searched photos (queries), the ranking and the suggested timelines of the current query under the
search options, the selected and the rejected sightings of that query, the confirmed sightings of all queries in
confirmation order, and the state of the Timeline tab (the chosen suggestion, the list or the timeline shown, the opened
sighting). Every ranking is computed by vehicle_search.search.search_embedding and every suggestion by
vehicle_search.suggest.suggest from the stored query embedding, so a change of the options never embeds the photo again;
the query is scored against the index once per ranking (vehicle_search.search.score), and the list, the closest
sightings and the suggestions are computed from these scores.

  search(s, index, embedding, photo, options, thumb)  a new query: rank its sightings, select the best one
  pick(s, index, example, camera, embedding, photo, options, thumb)
                                                      an example photo put into the query panel and searched
  drop_example(s)                                     the photo in the panel is no longer the example (upload, removal)
  set_options(s, index, options)                      re-rank the current query under new options
  select(s, sid), confirm(s, sid), reject(s, index, sid), clear(s)
  view(s)                                             "empty", "results" or "not_found"
Timeline tab (the latest query, s.queries[-1]):
  use(s, group), change(s), back(s)                   choose a suggestion, return to the list, return to the timeline
  confirm_all(s), open_sighting(s, sid), close(s)
  timeline_rows(s), timeline_view(s)                  the rows of the timeline; "none", "list" or "timeline"
  play(s), stop(s), prepared(s, token, video), failed(s, token, error), playback_view(s)
                                                      playback of the timeline: its video is prepared by the app
                                                      (playback.py) outside the session's events; a change of the rows
                                                      during playback asks for the video of the new rows

A transition that ranks (search, set_options, reject) computes the ranking first and changes the session only when it
succeeds; a ValueError (a camera or scenario the index does not have) leaves the session as it was.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from vehicle_search.search import Hit, score, search_embedding
from vehicle_search.suggest import suggest

CLOSEST = 3  # "Not found": number of closest sightings listed below the threshold
SUGGESTIONS = 3  # suggested timelines shown on the Timeline tab
ALL_CAMERAS = "All cameras"  # choice of the camera filter that stands for no filter
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # names of the suggestions by rank: Suggestion A, B, C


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
    example: str | None = None       # camera of the example photo searched; None: a photo of the user
    number: int | None = None        # its number among the photos of the user in the session ("Query 2"); None: an example


@dataclass(frozen=True)
class Confirmation:
    sighting_id: str
    query: int               # Query.id of the search in which the sighting was confirmed
    # the sighting with its score against that query (Hit of the search or of a suggestion), for the Timeline; not part
    # of the identity of a confirmation
    hit: Hit | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Chosen:
    """The suggestion chosen with "Use this timeline", as it was at that moment."""
    letter: str              # "A", "B", "C": its rank among the suggestions shown
    group: int               # group id of the linking
    hits: tuple              # its sightings [Hit] (score against the query), in time order


@dataclass(frozen=True)
class Row:
    """One sighting on the timeline."""
    hit: Hit
    status: str              # "confirmed" or "suggested"


@dataclass
class Playback:
    """"Play timeline": the sightings of its video, in the order of the rows, and the video once it is prepared."""
    ids: tuple                     # sighting ids of the timeline's rows, in order
    token: int                     # number of the preparation in the session (Session.plays); an older one is outdated
    reason: str = "play"           # "play": after Play timeline; "change": the rows changed while it was played
    video: object = None           # the prepared video (app: its URL, key and clip table); None while it is prepared
    error: str | None = None       # why the video could not be prepared


@dataclass
class Session:
    options: Options = field(default_factory=Options)
    queries: list = field(default_factory=list)    # every searched photo [Query], in search order
    current: Query | None = None                   # the query whose results are shown; None: empty state
    result: object = None                          # SearchResult of `current`: listed hits only (rejected ones removed;
                                                   # found is False when no hit is left)
    closest: list = field(default_factory=list)    # "Not found": the best sightings without a cut [Hit]
    selected: str | None = None                    # sighting id shown in the detail
    rejected: list = field(default_factory=list)   # sighting ids rejected for the current query
    confirmed: list = field(default_factory=list)  # [Confirmation] in confirmation order, all queries
    frames: tuple | None = None                    # (sighting id, supporting frames) of the selected sighting (app cache)
    clears: int = 0                                # number of clears and picked examples (the server replaced the photo):
                                                   # a search clicked before either is not applied after it
    example: str | None = None                     # id of the example photo in the query panel; None: none picked, or the
                                                   # photo was replaced since (upload, removal, Clear)
    holds_photo: bool = False                      # the query panel holds a photo (an upload or a picked example's photo);
                                                   # False after Clear or a removal (the app ignores late changes then)
    suggestions: object = None                     # SuggestionResult of `current` (rejected sightings left out); None:
                                                   # no current query, or an index without a linking
    chosen: Chosen | None = None                   # the suggestion chosen for the latest query
    listing: bool = False                          # "Change suggestion" pressed since the last confirmation: list shown
    opened: str | None = None                      # sighting id opened in the detail of the Timeline tab
    opened_frames: tuple | None = None             # (sighting id, supporting frames) of the opened sighting (app cache)
    playback: Playback | None = None               # the timeline being played; None: not played
    plays: int = 0                                 # number of preparations of a video in the session (Playback.token)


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
    """(result, closest, suggestions) of a query under the options, the rejected sightings left out and the next ones
    moved up. `found` is False ("Not found") when no sighting that is not rejected reaches the threshold, also when
    rejected ones do; the closest sightings (without a cut, rejected ones left out) are listed then. The suggestions use
    the same scenario, cameras and threshold as the list (None for an index without a linking). The query is scored
    against the index once, and all three are computed from these scores. Raises ValueError for filters the index does
    not have; nothing of the session is changed here."""
    kw = dict(scenario=options.scenario, cameras=list(options.cameras) or None)
    sc = score(embedding, index)[0]  # the scores of the query against every sighting, by the index's matching method
    res = search_embedding(index, embedding, top_k=options.top_k + len(rejected), threshold=options.cut, scores=sc, **kw)
    hits = _without(res.hits, rejected, options.top_k)  # empty only if every sighting at or above the threshold is rejected
    closest = [] if hits else _without(search_embedding(
        index, embedding, top_k=CLOSEST + len(rejected), threshold=None, scores=sc, **kw).hits, rejected, CLOSEST)
    sugg = None if index.groups is None else suggest(
        index, sc, top_k=SUGGESTIONS, threshold=options.cut, exclude=list(rejected), **kw)
    return replace(res, hits=hits, found=bool(hits)), closest, sugg


def _commit(s, ranking):
    """Store a ranking; the selection is kept if its sighting is still listed and moves to the first one otherwise."""
    s.result, s.closest, s.suggestions = ranking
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


# ---- Timeline tab ----

def latest(s):
    """The query the Timeline tab belongs to: the latest search of the session (None before the first)."""
    return s.queries[-1] if s.queries else None


def confirmations(s):
    """Confirmations of the latest query, in confirmation order."""
    q = latest(s)
    return [c for c in s.confirmed if q is not None and c.query == q.id]


def timeline_rows(s):
    """Rows of the timeline: the confirmed sightings of the latest query and the sightings of the chosen suggestion that
    are neither confirmed nor rejected; ordered by scenario, start time, end time and sighting id."""
    conf = confirmations(s)
    done = {c.sighting_id for c in conf}
    rows = [Row(c.hit, "confirmed") for c in conf if c.hit is not None]
    if s.chosen is not None:
        rows += [Row(h, "suggested") for h in s.chosen.hits if h.sighting_id not in done and h.sighting_id not in s.rejected]
    return sorted(rows, key=lambda r: (r.hit.scenario, r.hit.start_time, r.hit.end_time, r.hit.sighting_id))


def row_of(s, sid):
    return next((r for r in timeline_rows(s) if r.hit.sighting_id == sid), None)


def opened_row(s):
    return row_of(s, s.opened) if s.opened else None


def timeline_view(s):
    """What the Timeline tab shows: "none" before the first search; "timeline" (state B) when it has rows and a
    suggestion is chosen or "Change suggestion" was not pressed since the last confirmation; "list" (state A) otherwise."""
    if latest(s) is None:
        return "none"
    return "timeline" if timeline_rows(s) and (s.chosen is not None or not s.listing) else "list"


def _settle(s):
    """After a change of the timeline: a chosen suggestion none of whose sightings is left on it is dropped, the
    opened sighting is closed when it is no longer on it, and playback follows the rows (_follow)."""
    ids = {r.hit.sighting_id for r in timeline_rows(s)}
    if s.chosen is not None and not ids & {h.sighting_id for h in s.chosen.hits}:
        s.chosen = None
    if s.opened is not None and s.opened not in ids:
        s.opened = s.opened_frames = None
    _follow(s)


def _row_ids(s):
    return tuple(r.hit.sighting_id for r in timeline_rows(s))


def _follow(s):
    """Playback after a transition: it stops when the timeline is no longer shown; when its rows changed (a sighting
    removed, added or confirmed from the Search tab, Clear), the video of the new rows is asked for (reason "change"),
    which the app makes from the kept clips and the new ones. A change of a status alone keeps the video."""
    pb = s.playback
    if pb is None:
        return
    if timeline_view(s) != "timeline":
        s.playback = None
    elif _row_ids(s) != pb.ids:
        s.plays += 1
        s.playback = Playback(_row_ids(s), s.plays, "change")


def play(s):
    """"Play timeline": the video of the rows is asked for (the app prepares it); the opened sighting is closed."""
    if s.playback is None and timeline_view(s) == "timeline":
        s.plays += 1
        s.playback = Playback(_row_ids(s), s.plays)
        s.opened = s.opened_frames = None
    return s


def stop(s):
    """"Stop playing" (or Cancel while the video is prepared)."""
    s.playback = None
    return s


def prepared(s, token, video):
    """The app made the video of preparation `token` -> True if it is still the one asked for (then it is shown)."""
    pb = s.playback
    if pb is None or pb.token != token or pb.video is not None:
        return False
    pb.video, pb.error = video, None
    return True


def failed(s, token, error):
    """The video of preparation `token` cannot be made -> True if it is still the one asked for."""
    pb = s.playback
    if pb is None or pb.token != token:
        return False
    pb.error = str(error)
    return True


def playback_view(s):
    """"none", "preparing", "playing" or "failed"."""
    pb = s.playback
    if pb is None:
        return "none"
    if pb.error is not None:
        return "failed"
    return "preparing" if pb.video is None else "playing"


def use(s, group):
    """Choose the listed suggestion of a linking group ("Use this timeline"): its sightings that are neither confirmed nor
    rejected become the suggested rows, replacing those of an earlier choice; confirmed sightings stay."""
    sg = next((x for x in (s.suggestions.suggestions if s.suggestions is not None else []) if x.group == group), None)
    if sg is not None:
        s.chosen, s.listing = Chosen(LETTERS[sg.rank - 1], sg.group, tuple(sg.sightings)), False
        _settle(s)
    return s


def change(s):
    """"Change suggestion": the suggested rows leave, the confirmed ones stay, and the list is shown."""
    s.chosen, s.listing = None, True
    _settle(s)
    return s


def back(s):
    """"Back to timeline": show the timeline with the confirmed sightings."""
    s.listing = False
    _follow(s)
    return s


def open_sighting(s, sid):
    if row_of(s, sid) is not None:
        s.opened = sid
    return s


def close(s):
    s.opened = s.opened_frames = None
    return s


# ---- transitions of both tabs ----

def search(s, index, embedding, photo, options, thumb=None, example=None):
    """A new query with its photo and thumbnail (data URIs) and the options of the search; confirmed sightings of
    earlier queries stay, earlier queries keep only their id and thumbnail. The timeline starts anew. example: the
    camera of the example photo searched (None: a photo of the user)."""
    v = np.asarray(embedding, np.float32)
    ranking = _ranking(index, v, options, [])
    _retire(s.current)
    number = None if example else 1 + sum(q.example is None for q in s.queries)
    s.current = Query(id=len(s.queries) + 1, thumb=thumb, embedding=v, photo=photo, example=example, number=number)
    s.queries.append(s.current)
    s.options, s.rejected, s.selected = options, [], None
    s.chosen, s.listing, s.opened, s.opened_frames, s.playback = None, False, None, None, None
    _commit(s, ranking)
    return s


def pick(s, index, example, camera, embedding, photo, options, thumb=None):
    """An example photo (id `example`, cut from camera `camera`) picked under the query photo: it replaces the photo in
    the query panel, which marks it as selected, and is searched at once as a new query (search). Picking another
    example, or the same one again, is a new search. Like a clear, it makes a search clicked before it stale (clears)."""
    search(s, index, embedding, photo, options, thumb, camera)
    s.example = example
    s.clears += 1
    return s


def drop_example(s):
    """The photo in the query panel is no longer the picked example (a photo uploaded, or the photo removed): the
    example is no longer selected. The query and its results stay."""
    s.example = None
    return s


def set_options(s, index, options):
    """Rank and suggest again under new options; the rows of a chosen suggestion stay as chosen."""
    if s.current is not None:
        _commit(s, _ranking(index, s.current.embedding, options, s.rejected))
    s.options = options
    return s


def select(s, sid):
    if sid in listed(s):
        s.selected = sid
    return s


def confirm(s, sid):
    """Mark a sighting as a match of the latest query (once): a candidate listed on the Search tab or a suggested row of
    the timeline (also one that is not listed). The timeline is shown again if "Change suggestion" was pressed."""
    q = latest(s)
    if q is None or any(c.sighting_id == sid for c in confirmations(s)):
        return s
    h = hit(s, sid)
    if h is None:
        r = row_of(s, sid)
        h = r.hit if r is not None and r.status == "suggested" else None
    if h is not None:
        s.confirmed.append(Confirmation(sid, q.id, h))
        s.listing = False
        _follow(s)
    return s


def confirm_all(s):
    """Confirm every suggested row of the timeline, in time order."""
    for r in timeline_rows(s):
        if r.status == "suggested":
            confirm(s, r.hit.sighting_id)
    return s


def reject(s, index, sid):
    """Reject a sighting for the latest query: a candidate listed on the Search tab (Reject) or a row of the timeline
    (Remove), also one that is not listed. It joins the rejected sightings, loses its confirmation and leaves the list
    (the next candidate moves up; if it was selected, the selection moves to the candidate that takes its place), the
    suggestions and the timeline."""
    ids = listed(s)
    if latest(s) is None or (sid not in ids and row_of(s, sid) is None):
        return s
    rejected = [*s.rejected, sid]
    ranking = _ranking(index, s.current.embedding, s.options, rejected) if s.current is not None else None
    s.rejected = rejected
    s.confirmed = [c for c in s.confirmed if c != Confirmation(sid, latest(s).id)]
    if ranking is not None:
        pos, was_selected = (ids.index(sid) if sid in ids else None), s.selected == sid
        _commit(s, ranking)
        ids = listed(s)
        if was_selected and ids:
            s.selected = ids[min(pos, len(ids) - 1)]
    _settle(s)
    return s


def clear(s):
    """Back to the empty state; the options, the queries (id and thumbnail) and the confirmed sightings stay. The
    suggestions and the suggested rows go; the timeline shows the confirmed sightings of the latest query. No example
    is selected any more."""
    _retire(s.current)
    s.current, s.result, s.closest, s.selected, s.rejected, s.frames = None, None, [], None, [], None
    s.suggestions, s.chosen, s.listing, s.example, s.holds_photo = None, None, False, None, False
    _settle(s)
    s.clears += 1
    return s
