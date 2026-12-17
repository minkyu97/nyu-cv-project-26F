"""Session state and its transitions on the synthetic index: search, option changes (no new embedding), select, confirm,
reject, clear, "Not found" and the camera filter; on the linked index the Timeline tab: suggestions, choosing one,
change and back, confirm, confirm all, remove, the opened sighting, clear and a new search."""
from dataclasses import replace

import pytest
from conftest import ORDER, Q, SIGHTINGS

import session as ss
from vehicle_search.index import sighting_id
from vehicle_search.search import MATCHING, search_embedding
from vehicle_search.suggest import suggest_embedding

IDS = [sighting_id(s, c, t) for s, c, t, *_ in SIGHTINGS]
RANKED = [IDS[i] for i in ORDER]
S05 = [i for i in RANKED if i.startswith("S05")]


def searched(idx, **opts):
    return ss.search(ss.Session(), idx, Q, "data:photo", ss.Options(**opts))


def test_search_ranks_and_selects_the_best(idx):
    s = searched(idx, top_k=5)
    assert ss.view(s) == "results" and ss.listed(s) == RANKED[:5] and s.selected == RANKED[0]
    assert [h.rank for h in s.result.hits] == [1, 2, 3, 4, 5] and s.result.threshold is None and s.result.matches == 9
    assert s.current.id == 1 and s.current.photo == "data:photo" and s.queries == [s.current]
    ref = search_embedding(idx, Q, top_k=5, threshold=None)  # the ranking is the one of vehicle_search
    assert [(h.sighting_id, h.score) for h in s.result.hits] == [(h.sighting_id, h.score) for h in ref.hits]


def test_threshold_zero_is_no_cut_and_a_threshold_cuts(idx):
    assert ss.Options(threshold=0).cut is None and ss.Options(threshold=0.6).cut == 0.6
    s = searched(idx, top_k=10, threshold=0.6)
    assert ss.listed(s) == RANKED[:6] and s.result.matches == 6 and s.result.threshold == 0.6  # 0.95 0.9 0.8 0.7 0.7 0.6


def test_option_change_reranks_the_stored_embedding(idx):
    s = searched(idx, top_k=3)
    s.current.embedding = s.current.embedding.copy()  # the stored query is all a re-ranking needs (no photo, no model)
    ss.set_options(s, idx, ss.Options(top_k=3, scenario="S05", cameras=("c011", "c012")))
    assert ss.listed(s) == [IDS[2], IDS[3], IDS[4]] and s.selected == IDS[2]  # the old selection is no longer listed
    ss.select(s, IDS[4])
    ss.set_options(s, idx, ss.Options(top_k=5, scenario="S05", cameras=("c011", "c012")))
    assert s.selected == IDS[4] and len(ss.listed(s)) == 5  # a selection that stays listed is kept
    assert s.queries == [s.current]  # no new query


def test_options_before_a_search_are_only_stored(idx):
    s = ss.set_options(ss.Session(), idx, ss.Options(top_k=4))
    assert ss.view(s) == "empty" and s.result is None and s.options.top_k == 4


def test_select_does_not_rerank(idx):
    s = searched(idx, top_k=5)
    res = s.result
    ss.select(s, RANKED[3])
    assert s.selected == RANKED[3] and s.result is res and ss.selected_hit(s).sighting_id == RANKED[3]
    ss.select(s, "S05_c099_000001")  # not listed: ignored
    assert s.selected == RANKED[3]


def test_confirm_once_per_query_in_order(idx):
    s = searched(idx, top_k=5)
    ss.confirm(s, RANKED[2])
    ss.confirm(s, RANKED[0])
    ss.confirm(s, RANKED[2])
    ss.confirm(s, IDS[1])  # not listed (rank 9 > top_k): ignored
    assert s.confirmed == [ss.Confirmation(RANKED[2], 1), ss.Confirmation(RANKED[0], 1)]
    assert ss.is_confirmed(s, RANKED[2]) and not ss.is_confirmed(s, RANKED[1])
    ss.search(s, idx, Q, "data:photo2", ss.Options(top_k=5))  # a second query: earlier confirmations stay
    ss.confirm(s, RANKED[2])
    assert s.confirmed[-1] == ss.Confirmation(RANKED[2], 2) and len(s.confirmed) == 3 and s.current.id == 2


def test_reject_moves_the_next_candidate_up(idx):
    s = searched(idx, top_k=3)
    ss.select(s, RANKED[1])
    ss.confirm(s, RANKED[1])
    ss.reject(s, idx, RANKED[1])
    assert ss.listed(s) == [RANKED[0], RANKED[2], RANKED[3]] and s.rejected == [RANKED[1]]
    assert s.selected == RANKED[2]  # the card that took its place
    assert s.confirmed == []  # rejecting a confirmed sighting withdraws the confirmation
    assert [h.rank for h in s.result.hits] == [1, 3, 4]  # ranks stay those of the full ranking
    ss.set_options(s, idx, ss.Options(top_k=5))
    assert RANKED[1] not in ss.listed(s) and len(ss.listed(s)) == 5  # stays out after an option change
    ss.reject(s, idx, RANKED[-1])  # not listed: ignored
    assert s.rejected == [RANKED[1]]
    ss.search(s, idx, Q, "data:photo2", ss.Options(top_k=5))
    assert s.rejected == [] and ss.listed(s) == RANKED[:5]  # a new query starts without rejections


def test_reject_the_last_and_every_candidate(idx):
    s = searched(idx, top_k=10, threshold=0.75)  # three matches
    ss.select(s, RANKED[2])
    ss.reject(s, idx, RANKED[2])
    assert ss.listed(s) == RANKED[:2] and s.selected == RANKED[1]  # the last card: the selection moves up
    for sid in RANKED[:2]:
        ss.reject(s, idx, sid)
    # every sighting at or above the threshold rejected: "Not found", with the closest sightings that are not rejected
    assert ss.view(s) == "not_found" and not s.result.found and ss.listed(s) == [] and s.selected is None
    assert s.result.matches == 3 and [h.sighting_id for h in s.closest] == RANKED[3:6]
    ss.set_options(s, idx, ss.Options(top_k=10, threshold=0.6))
    assert ss.view(s) == "results" and ss.listed(s) == RANKED[3:6] and s.closest == []


def test_not_found_lists_the_closest_without_a_cut(idx):
    s = searched(idx, top_k=10, threshold=0.97)
    assert ss.view(s) == "not_found" and ss.listed(s) == [] and s.selected is None
    assert [h.sighting_id for h in s.closest] == RANKED[:3] and s.result.threshold == 0.97
    s = searched(idx, top_k=10, scenario="S05")
    ss.reject(s, idx, S05[0])
    ss.set_options(s, idx, ss.Options(top_k=10, scenario="S05", threshold=0.97))
    assert [h.sighting_id for h in s.closest] == S05[1:4]  # rejected sightings are not suggested again
    ss.set_options(s, idx, ss.Options(top_k=10, scenario="S05", threshold=0.5))
    assert ss.view(s) == "results"


def test_clear_keeps_options_queries_and_confirmations(idx):
    s = searched(idx, top_k=4, threshold=0.5)
    ss.confirm(s, RANKED[0])
    s.frames = (RANKED[0], [])
    ss.clear(s)
    assert ss.view(s) == "empty" and s.result is None and s.selected is None and s.frames is None and s.closest == []
    assert s.options == ss.Options(top_k=4, threshold=0.5) and len(s.queries) == 1
    assert s.confirmed == [ss.Confirmation(RANKED[0], 1)]


def test_camera_choice():
    A = ss.ALL_CAMERAS
    assert ss.camera_choice([A], ()) == ([A], ())
    assert ss.camera_choice([A, "c010"], ()) == (["c010"], ("c010",))  # a camera picked while "All cameras" is shown
    assert ss.camera_choice(["c010", "c011"], ("c010",)) == (["c010", "c011"], ("c010", "c011"))
    assert ss.camera_choice(["c010", A], ("c010",)) == ([A], ())  # "All cameras" picked again
    assert ss.camera_choice([], ("c010",)) == ([A], ())  # the last camera removed
    assert ss.camera_choice(None, ()) == ([A], ())


def test_a_failed_search_changes_nothing(idx):
    s = ss.Session()
    with pytest.raises(ValueError, match="camera c006 is not in the index"):
        ss.search(s, idx, Q, "data:photo", ss.Options(scenario="S05", cameras=("c006",)))
    assert ss.view(s) == "empty" and s.queries == [] and s.current is None and s.options == ss.Options()
    ss.search(s, idx, Q, "data:photo", ss.Options(top_k=3))
    res, current = s.result, s.current
    with pytest.raises(ValueError):
        ss.search(s, idx, Q, "data:other", ss.Options(scenario="S02", cameras=("c010",)))
    assert s.current is current and s.result is res and len(s.queries) == 1 and current.embedding is not None
    ss.confirm(s, ss.listed(s)[0])
    assert s.confirmed == [ss.Confirmation(ss.listed(s)[0], 1)]  # recorded under the query that is shown


def test_a_failed_option_change_changes_nothing(idx):
    s = searched(idx, top_k=3)
    before = (s.options, s.result, s.closest, s.selected)
    with pytest.raises(ValueError, match="scenario 'S04' is not in the index"):
        ss.set_options(s, idx, ss.Options(top_k=5, scenario="S04"))
    assert (s.options, s.result, s.closest, s.selected) == before
    with pytest.raises(ValueError):
        ss.set_options(s, idx, ss.Options(cameras=("c099",)))
    assert s.options == before[0] and ss.view(s) == "results"


def test_earlier_queries_keep_only_id_and_thumbnail(idx):
    s = ss.Session()
    ss.search(s, idx, Q, "data:photo1", ss.Options(top_k=3), thumb="data:thumb1")
    ss.search(s, idx, Q, "data:photo2", ss.Options(top_k=3), thumb="data:thumb2")
    first, second = s.queries
    assert (first.id, first.thumb, first.embedding, first.photo) == (1, "data:thumb1", None, None)
    assert second is s.current and second.embedding is not None and second.photo == "data:photo2"
    ss.clear(s)
    assert (second.thumb, second.embedding, second.photo) == ("data:thumb2", None, None) and len(s.queries) == 2


# ---- Timeline tab (linked index; groups in conftest.GROUPS) ----

def rows(s):
    return [(r.hit.sighting_id, r.status) for r in ss.timeline_rows(s)]


def groups(s):
    return [x.group for x in s.suggestions.suggestions]


def test_suggestions_follow_the_ranking(linked, idx):
    s = searched(linked, top_k=3)
    assert groups(s) == [0, 4, 2] and ss.timeline_view(s) == "list" and ss.timeline_rows(s) == []
    ref = suggest_embedding(linked, Q, top_k=3, threshold=None)  # the suggestions are those of vehicle_search
    assert s.suggestions == ref
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05"))
    assert groups(s) == [0, 2, 3]
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.75))
    assert groups(s) == [0] and s.suggestions.threshold == 0.75 and [h.row for h in s.suggestions.suggestions[0].sightings] == [0, 2, 5]
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", cameras=("c013",)))
    assert groups(s) == [2] and [h.sighting_id for h in s.suggestions.suggestions[0].sightings] == [IDS[7]]
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.97))
    assert not s.suggestions.found and ss.view(s) == "not_found"
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.75))
    ss.reject(s, linked, IDS[0])  # rejected sightings are left out of the suggestions, like sightings outside the filters
    assert groups(s) == [0] and [h.row for h in s.suggestions.suggestions[0].sightings] == [2, 5]
    ss.reject(s, linked, IDS[2])  # g0 keeps only row 5 (0.60), below the threshold: nothing to suggest, nothing listed
    assert not s.suggestions.found and ss.listed(s) == [] and s.rejected == [IDS[0], IDS[2]]
    assert ss.view(s) == "not_found" and [h.sighting_id for h in s.closest] == [IDS[3], IDS[4], IDS[5]]
    assert searched(idx, top_k=3).suggestions is None  # an index without a linking
    assert ss.clear(s).suggestions is None


def test_use_a_suggestion_fills_the_timeline(linked):
    s = searched(linked, top_k=3, scenario="S05", threshold=0.75)
    ss.use(s, 99)  # not a listed group: ignored
    assert s.chosen is None
    ss.use(s, 0)
    assert s.chosen.letter == "A" and s.chosen.group == 0 and ss.timeline_view(s) == "timeline"
    assert rows(s) == [(IDS[0], "suggested"), (IDS[2], "suggested"), (IDS[5], "suggested")]
    full = {h.sighting_id: h.score for h in search_embedding(linked, Q, top_k=None, threshold=None).hits}
    assert all(r.hit.score == full[r.hit.sighting_id] for r in ss.timeline_rows(s))  # the query's scores by the index
    assert s.confirmed == []


def test_another_suggestion_replaces_only_the_suggested_rows(linked):
    s = searched(linked, top_k=10, scenario="S05")
    assert groups(s) == [0, 2, 3]
    ss.confirm(s, IDS[4])  # confirmed on the Search tab: the timeline shows it
    assert ss.timeline_view(s) == "timeline" and rows(s) == [(IDS[4], "confirmed")] and s.chosen is None
    ss.use(s, 0)  # applied after a confirmation
    assert rows(s) == [(IDS[0], "suggested"), (IDS[2], "suggested"), (IDS[4], "confirmed"), (IDS[5], "suggested")]
    ss.use(s, 2)
    assert s.chosen.letter == "B" and rows(s) == [(IDS[3], "suggested"), (IDS[4], "confirmed"), (IDS[7], "suggested")]
    ss.use(s, 3)  # a suggestion holding a confirmed sighting: it stays confirmed
    assert s.chosen.letter == "C" and rows(s) == [(IDS[4], "confirmed")] and len(s.confirmed) == 1


def test_change_suggestion_and_back_to_timeline(linked):
    s = searched(linked, top_k=10, scenario="S05")
    ss.use(s, 0)
    ss.change(s)
    assert s.chosen is None and s.listing and ss.timeline_view(s) == "list" and rows(s) == []
    ss.use(s, 0)
    ss.confirm(s, IDS[2])
    ss.change(s)  # the suggested rows leave, the confirmed one stays, the list is shown
    assert ss.timeline_view(s) == "list" and rows(s) == [(IDS[2], "confirmed")]
    ss.back(s)
    assert ss.timeline_view(s) == "timeline" and rows(s) == [(IDS[2], "confirmed")] and s.chosen is None
    ss.change(s)
    ss.confirm(s, IDS[3])  # a confirmation shows the timeline again
    assert ss.timeline_view(s) == "timeline" and not s.listing and rows(s) == [(IDS[2], "confirmed"), (IDS[3], "confirmed")]


def test_confirm_and_confirm_all_on_the_timeline(linked):
    s = searched(linked, top_k=1, scenario="S05")
    assert ss.listed(s) == [IDS[0]]
    ss.use(s, 0)
    ss.confirm(s, IDS[5])  # a suggested row that is not listed on the Search tab
    assert s.confirmed == [ss.Confirmation(IDS[5], 1)] and s.confirmed[0].hit.score == pytest.approx(0.6)
    assert rows(s) == [(IDS[0], "suggested"), (IDS[2], "suggested"), (IDS[5], "confirmed")]
    ss.confirm(s, IDS[7])  # neither listed nor on the timeline: ignored
    ss.confirm(s, IDS[5])  # once
    assert len(s.confirmed) == 1
    ss.confirm_all(s)
    assert [c.sighting_id for c in s.confirmed] == [IDS[5], IDS[0], IDS[2]]  # the suggested rows in time order
    assert all(st == "confirmed" for _, st in rows(s)) and s.chosen.letter == "A"
    assert ss.is_confirmed(s, IDS[0])  # the listed card shows "Confirmed"


def test_remove_rejects_for_the_query(linked):
    s = searched(linked, top_k=3, scenario="S05")
    assert ss.listed(s) == [IDS[0], IDS[2], IDS[3]]
    ss.use(s, 0)
    ss.select(s, IDS[2])
    ss.reject(s, linked, IDS[2])  # Remove of a row that is listed: it leaves the list, the next candidate moves up
    assert ss.listed(s) == [IDS[0], IDS[3], IDS[4]] and s.selected == IDS[3] and s.rejected == [IDS[2]]
    assert rows(s) == [(IDS[0], "suggested"), (IDS[5], "suggested")]
    assert [h.sighting_id for h in s.suggestions.suggestions[0].sightings] == [IDS[0], IDS[5]]
    ss.confirm(s, IDS[5])
    ss.reject(s, linked, IDS[5])  # a confirmed row that is not listed: the confirmation goes, the list stays
    assert s.confirmed == [] and s.rejected == [IDS[2], IDS[5]] and rows(s) == [(IDS[0], "suggested")]
    assert ss.listed(s) == [IDS[0], IDS[3], IDS[4]] and s.selected == IDS[3]
    ss.reject(s, linked, IDS[7])  # neither listed nor on the timeline: ignored
    assert s.rejected == [IDS[2], IDS[5]]
    ss.reject(s, linked, IDS[0])  # Reject on the Search tab of the last row: the chosen suggestion goes, the list shows
    assert rows(s) == [] and s.chosen is None and ss.timeline_view(s) == "list"
    ss.set_options(s, linked, ss.Options(top_k=10, scenario="S05"))
    assert not {IDS[0], IDS[2], IDS[5]} & set(ss.listed(s))  # stay out after an option change


def test_open_and_close_a_sighting(linked):
    s = searched(linked, top_k=3, scenario="S05")
    ss.use(s, 0)
    ss.open_sighting(s, IDS[7])  # not on the timeline: ignored
    assert s.opened is None
    ss.open_sighting(s, IDS[5])
    assert s.opened == IDS[5] and ss.opened_row(s).hit.sighting_id == IDS[5] and ss.opened_row(s).status == "suggested"
    s.opened_frames = (IDS[5], [])
    ss.close(s)
    assert s.opened is None and s.opened_frames is None
    ss.open_sighting(s, IDS[5])
    ss.reject(s, linked, IDS[5])  # the opened sighting leaves the timeline: closed
    assert s.opened is None
    ss.confirm(s, IDS[2])
    ss.open_sighting(s, IDS[2])
    ss.change(s)  # stays open: the confirmed row stays
    assert s.opened == IDS[2]
    ss.use(s, 0)
    ss.open_sighting(s, IDS[0])
    ss.change(s)
    assert s.opened is None


def test_clear_keeps_the_confirmed_rows_with_their_scores(linked):
    s = searched(linked, top_k=3, scenario="S05")
    ss.use(s, 0)
    ss.confirm(s, IDS[2])
    ss.change(s)
    ss.clear(s)
    assert s.suggestions is None and s.chosen is None and not s.listing and ss.timeline_view(s) == "timeline"
    assert rows(s) == [(IDS[2], "confirmed")] and ss.timeline_rows(s)[0].hit.score == pytest.approx(0.8)
    ss.confirm(s, IDS[0])  # nothing is suggested or listed after a clear
    assert len(s.confirmed) == 1
    ss.change(s)
    assert ss.timeline_view(s) == "list"
    ss.back(s)
    ss.reject(s, linked, IDS[2])  # Remove after a clear: the confirmation goes
    assert s.confirmed == [] and ss.timeline_view(s) == "list" and ss.latest(s) is s.queries[-1]


def test_a_new_search_starts_a_new_timeline(linked):
    s = searched(linked, top_k=3, scenario="S05")
    ss.use(s, 0)
    ss.confirm(s, IDS[0])
    ss.open_sighting(s, IDS[0])
    ss.change(s)
    ss.search(s, linked, Q, "data:photo2", ss.Options(top_k=3))
    assert s.chosen is None and not s.listing and s.opened is None and rows(s) == [] and ss.timeline_view(s) == "list"
    assert s.confirmed == [ss.Confirmation(IDS[0], 1)]  # kept, but not on the timeline of the new query
    assert ss.timeline_view(ss.Session()) == "none"


def test_option_changes_keep_the_chosen_rows(linked):
    s = searched(linked, top_k=3, scenario="S05")
    ss.use(s, 2)
    before = rows(s)
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.75))
    assert rows(s) == before and s.chosen.group == 2 and groups(s) == [0]  # the list follows the options
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", cameras=("c010",)))
    assert rows(s) == before and groups(s) == [0, 1]


def test_removing_every_match_from_the_timeline_shows_not_found(linked):
    s = searched(linked, top_k=3, scenario="S05", threshold=0.75)
    ss.use(s, 0)
    assert ss.listed(s) == [IDS[0], IDS[2]] and rows(s) == [(IDS[0], "suggested"), (IDS[2], "suggested"), (IDS[5], "suggested")]
    ss.confirm(s, IDS[2])
    for sid in (IDS[0], IDS[2]):  # Remove on the timeline of both sightings at or above the threshold
        ss.reject(s, linked, sid)
    assert ss.view(s) == "not_found" and not s.result.found and s.selected is None
    assert [h.sighting_id for h in s.closest] == [IDS[3], IDS[4], IDS[5]] and s.confirmed == []
    assert not s.suggestions.found and rows(s) == [(IDS[5], "suggested")]  # the chosen rows that are left stay


# ---- one scoring of the query per ranking ----

def ranking_scoring_each_part(index, embedding, options, rejected):
    """The ranking as computed before the scores were shared: the list, the closest sightings and the suggestions each
    score the query themselves."""
    kw = dict(scenario=options.scenario, cameras=list(options.cameras) or None)
    res = search_embedding(index, embedding, top_k=options.top_k + len(rejected), threshold=options.cut, **kw)
    hits = ss._without(res.hits, rejected, options.top_k)
    closest = [] if hits else ss._without(
        search_embedding(index, embedding, top_k=ss.CLOSEST + len(rejected), threshold=None, **kw).hits, rejected, ss.CLOSEST)
    sugg = suggest_embedding(index, embedding, top_k=ss.SUGGESTIONS, threshold=options.cut, exclude=list(rejected), **kw)
    return replace(res, hits=hits, found=bool(hits)), closest, sugg


@pytest.fixture
def scorings(monkeypatch):
    """The scorings of queries against the index: one entry per call of the matching function (score() calls it once)."""
    calls, fn = [], MATCHING["cosine"]
    monkeypatch.setitem(MATCHING, "cosine", lambda Qs, index, **p: calls.append(len(Qs)) or fn(Qs, index, **p))
    return calls


def test_one_scoring_per_ranking_and_the_same_results(linked, scorings):
    for o in (ss.Options(top_k=3), ss.Options(top_k=3, scenario="S05", threshold=0.75), ss.Options(top_k=2, cameras=("c011", "c012")),
              ss.Options(top_k=10, scenario="S05", threshold=0.97), ss.Options(top_k=10, threshold=0.6)):
        for rejected in ([], [IDS[0]], [IDS[0], IDS[2], IDS[5]]):
            scorings.clear()
            got = ss._ranking(linked, Q, o, rejected)
            assert scorings == [1]  # one query, scored once: list, closest sightings and suggestions share the scores
            want = ranking_scoring_each_part(linked, Q, o, rejected)
            assert got[0].to_dict() == want[0].to_dict() and got[0].found == want[0].found
            assert got[1] == want[1] and got[2] == want[2]
    assert not ss._ranking(linked, Q, ss.Options(top_k=10, scenario="S05", threshold=0.97), [])[0].found  # "Not found" covered


def test_one_scoring_per_transition_that_ranks(linked, scorings):
    def count(step):
        scorings.clear()
        step()
        return len(scorings)

    s = ss.Session()
    assert count(lambda: ss.search(s, linked, Q, "data:x", ss.Options(top_k=3, scenario="S05"))) == 1
    assert count(lambda: ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.97))) == 1  # Not found
    assert ss.view(s) == "not_found" and len(s.closest) == 3
    assert count(lambda: ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05"))) == 1
    assert count(lambda: ss.reject(s, linked, ss.listed(s)[0])) == 1  # Reject on the Search tab
    ss.use(s, 0)
    assert count(lambda: ss.reject(s, linked, IDS[5])) == 1  # Remove of a row that is not listed
    for step in (lambda: ss.select(s, ss.listed(s)[0]), lambda: ss.confirm(s, ss.listed(s)[0]), lambda: ss.confirm_all(s),
                 lambda: ss.change(s), lambda: ss.back(s), lambda: ss.clear(s)):
        assert count(step) == 0  # transitions that do not rank do not score


# ---- playback of the timeline ----

def test_playback_follows_the_rows(linked):
    """Play asks for the video of the rows in their order; a change of a status keeps it; a change of the rows (Remove,
    a sighting confirmed from the Search tab) asks for the video of the new rows; an outdated preparation is ignored."""
    s = searched(linked, top_k=10, scenario="S05")
    ss.play(s)
    assert s.playback is None and ss.playback_view(s) == "none"  # the list is shown: nothing to play
    ss.use(s, 0)
    ss.open_sighting(s, IDS[2])
    ss.play(s)
    pb = s.playback
    assert (pb.ids, pb.token, pb.reason, pb.video, ss.playback_view(s)) == ((IDS[0], IDS[2], IDS[5]), 1, "play", None, "preparing")
    assert s.opened is None  # Play closes the opened sighting
    ss.play(s)
    assert s.playback is pb  # already played
    assert not ss.prepared(s, 0, "other") and ss.prepared(s, 1, {"url": "v"}) and ss.playback_view(s) == "playing"
    assert not ss.prepared(s, 1, {"url": "again"}) and pb.video == {"url": "v"}
    ss.confirm(s, IDS[2])
    ss.confirm_all(s)
    assert s.playback is pb and pb.video == {"url": "v"} and rows(s) == [(i, "confirmed") for i in (IDS[0], IDS[2], IDS[5])]
    ss.reject(s, linked, IDS[2])  # Remove during playback
    assert (s.playback.ids, s.playback.token, s.playback.reason, s.playback.video) == ((IDS[0], IDS[5]), 2, "change", None)
    assert not ss.prepared(s, 1, {"url": "late"}) and ss.prepared(s, 2, {"url": "w"})
    ss.confirm(s, IDS[3])  # confirmed on the Search tab (Add sighting): a new row
    assert s.playback.ids == (IDS[0], IDS[3], IDS[5]) and s.playback.token == 3
    assert not ss.failed(s, 2, "old") and ss.failed(s, 3, "no video") and ss.playback_view(s) == "failed"
    ss.stop(s)
    assert s.playback is None and ss.playback_view(s) == "none" and s.plays == 3


def test_playback_stops_when_the_timeline_is_left(linked):
    s = searched(linked, top_k=10, scenario="S05")
    ss.use(s, 0)
    ss.play(s)
    ss.change(s)  # Change suggestion: the list is shown
    assert s.playback is None and ss.timeline_view(s) == "list"
    ss.use(s, 0)
    ss.confirm(s, IDS[0])
    ss.play(s)
    ss.clear(s)  # the suggested rows go, the confirmed one stays: its video is asked for
    assert s.playback.ids == (IDS[0],) and s.playback.reason == "change"
    ss.reject(s, linked, IDS[0])  # no row left: the list is shown
    assert s.playback is None
    s = searched(linked, top_k=10, scenario="S05")
    ss.use(s, 0)
    ss.play(s)
    ss.search(s, linked, Q, "data:photo", ss.Options(top_k=10, scenario="S05"))  # a new search: a new timeline
    assert s.playback is None
    ss.use(s, 2)
    ss.play(s)
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05", threshold=0.75))  # the chosen rows stay as chosen
    assert s.playback is not None and s.playback.token == 2


# ---- example photos ----

def test_pick_an_example_searches_and_selects_it(idx):
    s = ss.Session(options=ss.Options(top_k=3))
    ss.pick(s, idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(top_k=3), "data:thumb")
    assert s.example == "s05_c010_1" and ss.view(s) == "results" and ss.listed(s) == RANKED[:3]
    assert s.current.example == "c010" and s.current.photo == "data:example" and s.current.thumb == "data:thumb"
    assert s.clears == 1  # a search clicked before the pick is not applied after it
    ss.search(s, idx, Q, "data:photo", s.options, example="c010")  # Search again with the example still in the panel
    assert s.example == "s05_c010_1" and s.current.id == 2 and s.current.example == "c010"


def test_upload_after_a_pick_drops_the_selection_and_keeps_the_query(idx):
    s = ss.pick(ss.Session(), idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(top_k=3))
    query, result = s.current, s.result
    ss.drop_example(s)
    assert s.example is None and s.current is query and s.result is result and ss.view(s) == "results"
    ss.search(s, idx, Q, "data:photo", s.options)  # the uploaded photo searched
    assert s.current.example is None and s.queries[0].example == "c010"


def test_clear_drops_the_selection(idx):
    s = ss.pick(ss.Session(), idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(top_k=3))
    ss.clear(s)
    assert s.example is None and ss.view(s) == "empty" and s.clears == 2


def test_pick_another_example_is_a_new_query(idx):
    s = ss.pick(ss.Session(), idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(top_k=3))
    ss.reject(s, idx, RANKED[1])
    ss.confirm(s, RANKED[0])
    first = s.current
    ss.pick(s, idx, "s05_c011_2", "c011", Q, "data:other", s.options)
    assert s.example == "s05_c011_2" and s.current.id == 2 and s.current.example == "c011" and s.rejected == []
    assert first.embedding is None and first.photo is None  # the earlier query keeps its id and thumbnail only
    assert ss.listed(s) == RANKED[:3] and ss.timeline_rows(s) == [] and s.clears == 2


def test_a_failed_pick_changes_nothing(idx):
    s = searched(idx, top_k=3)
    current = s.current
    with pytest.raises(ValueError, match="camera c006 is not in the index"):
        ss.pick(s, idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(scenario="S05", cameras=("c006",)))
    assert s.example is None and s.current is current and s.clears == 0


def test_only_the_photos_of_the_user_are_numbered(idx):
    s = ss.pick(ss.Session(), idx, "s05_c010_1", "c010", Q, "data:example", ss.Options(top_k=3))
    ss.search(s, idx, Q, "data:photo", s.options)
    ss.pick(s, idx, "s05_c010_1", "c010", Q, "data:example", s.options)  # the same example again
    ss.search(s, idx, Q, "data:photo", s.options)
    assert [(q.id, q.example, q.number) for q in s.queries] == [(1, "c010", None), (2, None, 1), (3, "c010", None), (4, None, 2)]
