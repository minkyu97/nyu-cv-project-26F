"""Suggested timelines (suggest.py) on a synthetic linked index: group scores and ranking, ties, the card values, filters,
excluded sightings, threshold semantics, agreement with search_embedding (also with excluded sightings), and bad inputs.
CPU only; no torch."""
import json
from dataclasses import replace

import numpy as np
import pytest
from test_link import build, random_specs

from vehicle_search import link, search, suggest
from vehicle_search.search import search_embedding

# (scenario, camera, frames, group, score of the query); synchronized time = (frame - 1) / 10
ROWS = [("S01", "c1", (1, 50), 0, 0.7), ("S01", "c2", (40, 90), 0, 0.9), ("S01", "c1", (100, 150), 0, 0.2),
        ("S01", "c3", (1, 30), 1, 0.8), ("S01", "c2", (1, 30), 1, 0.55), ("S01", "c3", (200, 260), 2, 0.85),
        ("S01", "c3", (300, 320), 0, 0.6), ("S02", "c1", (1, 20), 3, 0.95)]
SCORES = np.array([r[4] for r in ROWS], np.float32)
# group scores: g0 {0.7, 0.9, 0.2, 0.6}: max 0.9, mean 0.6, top3_mean 0.733; g1 {0.8, 0.55}: max 0.8, mean and top3 0.675;
# g2 {0.85}; g3 {0.95}
ORDER = {"max": [3, 0, 2, 1], "mean": [3, 2, 1, 0], "top3_mean": [3, 2, 0, 1]}


def make(tmp_path, threshold=None, group_score="max"):
    specs = [(s, c, i + 1, f[0], f[1], [1.0, 0.0]) for i, (s, c, f, _, _) in enumerate(ROWS)]
    idx = build(tmp_path / "idx", specs, threshold=threshold)
    return link.write_linking(idx.path, np.array([r[3] for r in ROWS]), "components", 0.5, group_score=group_score)


@pytest.fixture
def idx(tmp_path):
    return make(tmp_path)


def groups(res):
    return [s.group for s in res.suggestions]


@pytest.mark.parametrize("gs", ["max", "mean", "top3_mean"])
def test_ranking_by_group_score(idx, gs):
    res = suggest.suggest(idx, SCORES, top_k=None, group_score=gs)
    assert groups(res) == ORDER[gs] and [s.rank for s in res.suggestions] == [1, 2, 3, 4]
    assert res.found and res.group_score == gs and res.threshold is None and res.searched == 8 and res.candidates == 4
    ref = {"max": max, "mean": np.mean, "top3_mean": lambda x: np.mean(sorted(x)[-3:])}[gs]
    for s in res.suggestions:
        x = SCORES[[r for r, row in enumerate(ROWS) if row[3] == s.group]].astype(np.float64)
        assert s.score == pytest.approx(ref(x), abs=1e-12) and s.mean_similarity == pytest.approx(x.mean(), abs=1e-12)
    assert groups(suggest.suggest(idx, SCORES, group_score=gs)) == ORDER[gs][:3]  # top_k = 3 by default
    assert groups(suggest.suggest(idx, SCORES[None], top_k=1, group_score=gs)) == ORDER[gs][:1]  # scores [1, N] as from score()


def test_card_values(idx):
    s = suggest.suggest(idx, SCORES).suggestions[1]  # group 0
    assert s.group == 0 and s.scenario == "S01" and s.rows == [0, 1, 2, 6]  # time order
    assert s.camera_path == ["c1", "c2", "c1", "c3"] and s.num_sightings == 4 and s.num_cameras == 3
    assert (s.start_time, s.end_time) == (0.0, 31.9)
    assert [h.sighting_id for h in s.sightings] == ["S01_c1_000001", "S01_c2_000002", "S01_c1_000003", "S01_c3_000007"]
    full = {h.row: h for h in search_embedding(idx, np.array([1.0, 0.0]), top_k=None, threshold=None).hits}
    assert [h.rank for h in s.sightings] == [5, 2, 8, 6]  # ranks in the search without a cut
    for h in s.sightings:  # the record of each sighting is that of the search (whose scores differ here: all embeddings equal)
        assert h.score == float(SCORES[h.row]) and replace(h, rank=0, score=0) == replace(full[h.row], rank=0, score=0)
    # two sightings starting at the same time: end time, then row order; the camera path keeps both cameras
    g1 = suggest.suggest(idx, SCORES, top_k=None).suggestions[3]
    assert g1.rows == [3, 4] and g1.camera_path == ["c3", "c2"]
    json.dumps(suggest.suggest(idx, SCORES).to_dict())  # JSON-serialisable


def test_ties_follow_the_search_rank(idx):
    sc = SCORES.copy()
    sc[3] = sc[5]  # g1 and g2 tie on max (0.85); row 3 ranks before row 5 in the search (equal scores in row order)
    assert groups(suggest.suggest(idx, sc, top_k=None)) == [3, 0, 1, 2]


def test_filters(idx):
    assert groups(suggest.suggest(idx, SCORES, top_k=None, scenario="S01")) == [0, 2, 1]
    res = suggest.suggest(idx, SCORES, top_k=None, exclude_cameras="c2")  # g0 loses its best sighting: max 0.7
    assert groups(res) == [3, 2, 1, 0] and res.searched == 6
    g0 = res.suggestions[3]
    assert g0.rows == [0, 2, 6] and g0.score == pytest.approx(0.7) and g0.camera_path == ["c1", "c3"]
    assert [h.rank for h in g0.sightings] == [4, 6, 5]  # ranks among the searched sightings
    g1 = res.suggestions[2]
    assert g1.rows == [3] and g1.num_cameras == 1 and g1.mean_similarity == pytest.approx(0.8)
    assert groups(suggest.suggest(idx, SCORES, top_k=None, scenario="S01", exclude_cameras=["c2"])) == [2, 1, 0]
    assert groups(suggest.suggest(idx, SCORES, top_k=None, cameras=["c2"])) == [0, 1]
    assert not suggest.suggest(idx, SCORES, cameras=[]).found
    with pytest.raises(ValueError, match="camera c9 is not in the index"):
        suggest.suggest(idx, SCORES, cameras=["c9"])
    with pytest.raises(ValueError, match="scenario 'S09' is not in the index"):
        suggest.suggest(idx, SCORES, scenario="S09")


def test_exclude_leaves_sightings_out_like_the_filters(idx):
    res = suggest.suggest(idx, SCORES, top_k=None, exclude=["S01_c2_000002"])  # row 1 (0.9), the best sighting of group 0
    assert groups(res) == [3, 2, 1, 0] and res.searched == 7
    g0 = res.suggestions[3]
    assert g0.rows == [0, 2, 6] and g0.score == pytest.approx(0.7) and g0.camera_path == ["c1", "c3"]
    assert [h.rank for h in g0.sightings] == [4, 7, 5]  # ranks among the searched sightings
    assert [h.rank for h in suggest.suggest(idx, SCORES, top_k=None).suggestions[1].sightings] == [5, 2, 8, 6]  # with row 1
    assert res == suggest.suggest(idx, SCORES, top_k=None, exclude="S01_c2_000002")  # one id as a string
    for none in (None, [], ()):  # nothing excluded: the result without the argument
        assert suggest.suggest(idx, SCORES, top_k=None, exclude=none) == suggest.suggest(idx, SCORES, top_k=None)
    # a group whose only sighting at or above the threshold is excluded is not suggested
    assert groups(suggest.suggest(idx, SCORES, top_k=None, threshold=0.86)) == [3, 0]
    res = suggest.suggest(idx, SCORES, top_k=None, threshold=0.86, exclude={"S01_c2_000002"})
    assert groups(res) == [3] and res.candidates == 1
    assert not suggest.suggest(idx, SCORES, threshold=0.86, exclude=["S01_c2_000002", "S02_c1_000008"]).found
    assert groups(suggest.suggest(idx, SCORES, top_k=None, exclude=("S01_c3_000006",))) == [3, 0, 1]  # g2 entirely
    res = suggest.suggest(idx, SCORES, top_k=None, scenario="S01", exclude=["S01_c2_000002", "S01_c3_000006"])
    assert groups(res) == [1, 0] and res.searched == 5  # with the filters
    assert suggest.suggest_embedding(idx, np.array([1.0, 0.0]), top_k=None, exclude=["S01_c1_000001"]).searched == 7
    with pytest.raises(ValueError, match="sighting S01_c9_000001 is not in the index"):
        suggest.suggest(idx, SCORES, exclude=["S01_c9_000001"])
    for bad in (5, [1], {"S01_c1_000001": 1}):
        with pytest.raises(ValueError, match="exclude must be sighting ids"):
            suggest.suggest(idx, SCORES, exclude=bad)


def test_threshold_one_member_suffices_and_all_members_are_shown(idx, tmp_path):
    res = suggest.suggest(idx, SCORES, top_k=None, threshold=0.86)
    assert groups(res) == [3, 0] and res.candidates == 2 and res.threshold == 0.86
    assert res.suggestions[1].rows == [0, 1, 2, 6]  # 0.2, 0.6 and 0.7 are below the threshold and still shown
    assert groups(suggest.suggest(idx, SCORES, top_k=None, threshold=0.86, group_score="mean")) == [3, 0]
    assert groups(suggest.suggest(idx, SCORES, top_k=1, threshold=0.86)) == [3]
    t = float(SCORES[1])  # a score equal to the threshold passes (float32 score compared in double precision)
    assert groups(suggest.suggest(idx, SCORES, top_k=None, threshold=t)) == [3, 0]
    res = suggest.suggest(idx, SCORES, threshold=0.96)
    assert not res.found and res.suggestions == [] and res.candidates == 0
    m = make(tmp_path / "m", threshold=0.82, group_score="mean")  # the manifest's threshold and group score
    res = suggest.suggest(m, SCORES, top_k=None)
    assert res.threshold == 0.82 and res.group_score == "mean" and groups(res) == [3, 2, 0]
    assert groups(suggest.suggest(m, SCORES, top_k=None, threshold=None, group_score="max")) == ORDER["max"]


def test_agreement_with_search_on_random_indexes(tmp_path):
    """There is a suggestion exactly when the search finds a hit; with the max group score the first suggestion holds the
    first hit; every suggested sighting carries its search rank and score; without a cut the suggestions cover exactly
    the searched sightings, each group with its searched sightings."""
    idx = build(tmp_path / "idx", random_specs(60, seed=11))
    g = link.link(idx, "average", 0.3)
    idx = link.write_linking(idx.path, g, "average", 0.3)
    rng = np.random.default_rng(0)
    for q in rng.normal(size=(10, idx.embeddings.shape[1])):
        for t in (None, 0.0, 0.3, 0.6, 0.9):
            for kw in ({}, dict(exclude_cameras="c1"), dict(cameras=["c2", "c3"])):
                res = suggest.suggest_embedding(idx, q, top_k=None, threshold=t, **kw)
                hits = search_embedding(idx, q, top_k=None, threshold=t, **kw)
                assert res.found == hits.found and res.searched == hits.searched
                if res.found:
                    assert hits.hits[0].row in res.suggestions[0].rows
                full = {h.row: h for h in search_embedding(idx, q, top_k=None, threshold=None, **kw).hits}
                for s in res.suggestions:
                    assert all(full[h.row].rank == h.rank and full[h.row].score == h.score for h in s.sightings)
                    assert sorted(s.rows) == sorted(r for r in full if g[r] == s.group)
                if t is None:
                    assert sorted(r for s in res.suggestions for r in s.rows) == sorted(full)
        assert suggest.suggest_embedding(idx, q, top_k=None) == suggest.suggest(idx, search.score(q, idx), top_k=None)


def test_agreement_with_search_holds_with_exclusions(tmp_path):
    """With sightings excluded, there is a suggestion exactly when the search finds a hit that is not excluded; with the
    max group score the first suggestion holds the first such hit; no suggestion holds an excluded sighting; without a cut
    the suggestions cover exactly the searched sightings that are not excluded."""
    idx = build(tmp_path / "idx", random_specs(60, seed=11))
    idx = link.write_linking(idx.path, link.link(idx, "average", 0.3), "average", 0.3)
    ids = np.array([x["sighting_id"] for x in idx.sightings])
    rng = np.random.default_rng(1)
    for q in rng.normal(size=(10, idx.embeddings.shape[1])):
        for t in (None, 0.0, 0.3, 0.6, 0.9):
            for kw in ({}, dict(exclude_cameras="c1"), dict(cameras=["c2", "c3"])):
                hits = search_embedding(idx, q, top_k=None, threshold=t, **kw).hits
                searched = {h.sighting_id for h in search_embedding(idx, q, top_k=None, threshold=None, **kw).hits}
                for ex in (rng.choice(ids, 15, replace=False).tolist(), [h.sighting_id for h in hits[:1]],
                           [h.sighting_id for h in hits[:3]]):
                    res = suggest.suggest_embedding(idx, q, top_k=None, threshold=t, exclude=ex, **kw)
                    left = [h for h in hits if h.sighting_id not in ex]
                    rows = [r for s in res.suggestions for r in s.rows]
                    assert res.found == bool(left) and res.searched == len(searched - set(ex))
                    assert not set(ids[rows].tolist()) & set(ex)
                    if res.found:
                        assert left[0].row in res.suggestions[0].rows
                    if t is None:
                        assert sorted(rows) == sorted(h.row for h in left)


def test_bad_inputs(idx, tmp_path):
    plain = build(tmp_path / "plain", [("S01", "c1", 1, 1, 10, [1.0, 0.0])])
    with pytest.raises(ValueError, match="has no linking"):
        suggest.suggest(plain, np.ones(1))
    for bad in (np.ones(7), np.ones((2, 8)), np.r_[SCORES[:7], np.nan], np.array(["a"] * 8)):
        with pytest.raises(ValueError, match="scores must be 8 finite numbers"):
            suggest.suggest(idx, bad)
    for k in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="top_k must be"):
            suggest.suggest(idx, SCORES, top_k=k)
    with pytest.raises(ValueError, match="group_score must be one of"):
        suggest.suggest(idx, SCORES, group_score="median")
    unstored = replace(plain, groups=np.zeros(1, np.int64))  # groups without a linking entry (as in the experiments)
    with pytest.raises(ValueError, match="no linking entry to take the group score from"):
        suggest.suggest(unstored, np.ones(1))
    assert suggest.suggest(unstored, np.ones(1), group_score="mean").found
    with pytest.raises(ValueError, match="threshold must be"):
        suggest.suggest(idx, SCORES, threshold=float("inf"))
    with pytest.raises(ValueError, match="vector must be one embedding"):
        suggest.suggest_embedding(idx, np.ones((1, 2)))
