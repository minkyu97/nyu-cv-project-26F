"""Session state and its transitions on the synthetic index: search, option changes (no new embedding), select, confirm,
reject, clear, "Not found" and the camera filter."""
import pytest
from conftest import ORDER, Q, SIGHTINGS

import session as ss
from vehicle_search.index import sighting_id
from vehicle_search.search import search_embedding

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
    assert ss.view(s) == "results" and ss.listed(s) == [] and s.selected is None and s.result.matches == 3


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
