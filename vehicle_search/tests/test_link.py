"""Linking (link.py) on synthetic indexes: the three methods, the same-camera constraint, the time gates, determinism,
group numbering, storage in the index (groups.json + manifest entry), its validation by load_index, and the command line.
CPU only; no torch."""
import json
import os

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components

from vehicle_search import index as index_mod
from vehicle_search import link, suggest
from vehicle_search.index import FORMAT_VERSION, IndexFormatError, load_index, sighting_id, write_index

FPS = 10.0


def build(path, specs, threshold=None):
    """Index from specs [(scenario, camera, track id, first frame, last frame, embedding)]; synchronized time =
    (frame - 1) / FPS in every camera. Embeddings are L2-normalised here."""
    sightings, E, rows, off, thumbs = [], [], [], [0], {}
    for scen, cam, tid, f0, f1, e in specs:
        sid = sighting_id(scen, cam, tid)
        k = f1 - f0 + 1
        e = np.asarray(e, np.float64)
        E.append(e / np.linalg.norm(e))
        rows.append(np.c_[np.arange(f0, f1 + 1), np.tile([10, 12, 20, 15, 0.9], (k, 1))])
        sightings.append(dict(sighting_id=sid, scenario=scen, camera=cam, track_id=tid, first_frame=f0, last_frame=f1,
                              num_detections=k, start_time=(f0 - 1) / FPS, end_time=(f1 - 1) / FPS, embedding_frames=[f0],
                              thumbnail=f"thumbs/{sid}.jpg"))
        off.append(off[-1] + k)
        thumbs[sid] = b"\xff\xd8 not a real jpeg"
    scens = list(dict.fromkeys(s[0] for s in specs))
    cams = [dict(scenario=s, camera=c, frame_count=10000, frame_range=[1, 10000], fps=FPS, time_offset=0.0, width=64, height=48,
                 tracks=1, tracklets=1, sightings=1) for s, c in dict.fromkeys((s[0], s[1]) for s in specs)]
    manifest = dict(format_version=FORMAT_VERSION, created_utc="2026-12-01T00:00:00Z", scenarios=scens, cameras=cams,
                    counts=dict(sightings=len(sightings), boxes=off[-1]), config=dict(embedder={"name": "siglip2_b_256"}),
                    models=dict(embedder={"name": "siglip2_b_256"}), embedding_dim=len(specs[0][5]),
                    matching=dict(method="cosine", params={}), threshold=threshold, code=dict(git_commit=None, git_dirty=None))
    return load_index(write_index(str(path), manifest, sightings, np.array(E, np.float32), np.concatenate(rows), np.array(off), thumbs))


def unit(*angles_deg):
    """Unit vectors in the plane at the given angles: cos(angle difference) is their similarity."""
    return [np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0]) for a in angles_deg]


def random_specs(n=60, cams=("c1", "c2", "c3"), d=8, seed=0, vehicles=12, scen="S01"):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(vehicles, d))
    out = []
    for i in range(n):
        f0 = int(rng.integers(1, 2000))
        out.append((scen, cams[i % len(cams)], i + 1, f0, f0 + int(rng.integers(5, 300)),
                    centres[rng.integers(vehicles)] + 0.6 * rng.normal(size=d)))
    return out


def violations(idx, groups):
    """Pairs in one group that the constraint forbids, and groups spanning two scenarios."""
    bad = 0
    for g in np.unique(groups):
        m = [idx.sightings[r] for r in np.flatnonzero(groups == g)]
        bad += int(link.conflicts(m).sum()) // 2 + (len({s["scenario"] for s in m}) > 1)
    return bad


# ---- methods ----

def test_components_chain_and_group_numbering(tmp_path):
    # rows 0-1-2 form a chain (similarity cos 30 deg = 0.866 between neighbours, cos 60 deg = 0.5 end to end); row 3 is far
    v = unit(0, 30, 60, 150)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, v[3]), ("S01", "c2", 1, 1, 10, v[0]), ("S01", "c3", 1, 1, 10, v[1]),
                                 ("S01", "c4", 1, 1, 10, v[2])])
    assert link.link(idx, "components", 0.8).tolist() == [0, 1, 1, 1]  # ids in the order of the first row of each group
    assert link.link(idx, "components", 0.9).tolist() == [0, 1, 2, 3]
    assert link.link(idx, "components", -1.0).tolist() == [0, 0, 0, 0]


def test_average_merge_order(tmp_path):
    v = unit(0, 30, 60)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, v[0]), ("S01", "c2", 1, 1, 10, v[1]), ("S01", "c3", 1, 1, 10, v[2])])
    # the first merge joins rows 0 and 1 (tie with 1-2 at 0.866, lower rows first); then the mean of 0-2 and 1-2 is 0.683
    assert link.link(idx, "average", 0.8).tolist() == [0, 0, 1]
    assert link.link(idx, "average", 0.68).tolist() == [0, 0, 0]
    assert link.link(idx, "average", 0.69).tolist() == [0, 0, 1]


def test_same_camera_overlap_is_never_linked(tmp_path):
    v = unit(0, 1, 2)
    # rows 0 and 1: same camera, frames 1-50 and 50-80 overlap at frame 50; row 2 in another camera links to both
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 50, v[0]), ("S01", "c1", 2, 50, 80, v[1]), ("S01", "c2", 1, 1, 80, v[2])])
    for method, k in (("components", None), ("average", None), ("mutual_knn", 2)):
        g = link.link(idx, method, 0.0, k)
        assert g[0] != g[1] and violations(idx, g) == 0
        assert g[2] == g[1]  # the more similar of the two (cos 1 deg against cos 2 deg)
    # fragments that do not overlap are linked
    idx = build(tmp_path / "j", [("S01", "c1", 1, 1, 49, v[0]), ("S01", "c1", 2, 50, 80, v[1])])
    assert link.link(idx, "components", 0.9).tolist() == [0, 0]


def test_constraint_holds_on_random_indexes(tmp_path):
    idx = build(tmp_path / "i", random_specs(80, seed=3))
    for method, k in (("components", None), ("average", None), ("mutual_knn", 3)):
        for t in (-1.0, 0.0, 0.3, 0.6):
            for gate in (None, dict(name="max_gap", params=dict(seconds=20.0))):
                assert violations(idx, link.link(idx, method, t, k, gate)) == 0


def test_components_equal_connected_components_without_conflicts(tmp_path):
    specs = [(s, f"c{i}", t, f0, f1, e) for i, (s, _, t, f0, f1, e) in enumerate(random_specs(50, seed=1))]  # one camera each
    idx = build(tmp_path / "i", specs)
    S = link.similarities(idx.embeddings)
    for t in (0.2, 0.5, 0.8):
        _, ref = connected_components(S >= t, directed=False)
        assert same_partition(link.link(idx, "components", t), ref)
        gaps = link.time_gaps(idx.sightings)
        _, ref = connected_components((S >= t) & (gaps <= 15), directed=False)
        assert same_partition(link.link(idx, "components", t, gate=dict(name="max_gap", params=dict(seconds=15))), ref)


def test_average_equals_scipy_upgma_without_conflicts(tmp_path):
    specs = [(s, f"c{i}", t, f0, f1, e) for i, (s, _, t, f0, f1, e) in enumerate(random_specs(40, seed=2))]
    idx = build(tmp_path / "i", specs)
    D = 1 - link.similarities(idx.embeddings)
    Z = linkage(D[np.triu_indices(len(D), 1)], method="average")
    for t in (0.1, 0.4, 0.7):
        assert same_partition(link.link(idx, "average", t), fcluster(Z, 1 - t, criterion="distance"))


def test_mutual_knn(tmp_path):
    v = unit(0, 10, 25, 90)  # similarities 0-1 0.985, 1-2 0.966, 0-2 0.906, 2-3 0.423, 1-3 0.174, 0-3 0
    idx = build(tmp_path / "i", [("S01", f"c{i}", 1, 1, 10, x) for i, x in enumerate(v)])
    # 1-NN: 0 -> 1, 1 -> 0, 2 -> 1, 3 -> 2: the only mutual pair is 0-1
    assert link.link(idx, "mutual_knn", 0.0, 1).tolist() == [0, 0, 1, 2]
    # 2-NN: 0 -> {1, 2}, 1 -> {0, 2}, 2 -> {1, 0}, 3 -> {2, 1}: 0, 1, 2 are mutual neighbours, 3 is no one's
    assert link.link(idx, "mutual_knn", 0.0, 2).tolist() == [0, 0, 0, 1]
    assert link.link(idx, "mutual_knn", 0.95, 2).tolist() == [0, 0, 0, 1]  # 0-2 below 0.95, joined through the chain 0-1-2
    assert link.link(idx, "mutual_knn", 0.99, 2).tolist() == [0, 1, 2, 3]


def test_max_gap_gate(tmp_path):
    v = unit(0, 1, 2)
    # three cameras: 0-10 s, 30-40 s (gap 20 s), 45-60 s (gap 5 s)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 101, v[0]), ("S01", "c2", 1, 301, 401, v[1]), ("S01", "c3", 1, 451, 601, v[2])])
    gate = lambda s: dict(name="max_gap", params=dict(seconds=s))  # noqa: E731
    assert link.link(idx, "components", 0.5, gate=gate(25)).tolist() == [0, 0, 0]
    assert link.link(idx, "components", 0.5, gate=gate(10)).tolist() == [0, 1, 1]
    assert link.link(idx, "average", 0.5, gate=gate(10)).tolist() == [0, 1, 1]
    assert link.link(idx, "mutual_knn", 0.5, 2, gate=gate(10)).tolist() == [0, 1, 1]
    # a chain may span more than the gap, but its sightings in time order never leave a gap above it
    assert link.link(idx, "components", 0.5, gate=gate(20)).tolist() == [0, 0, 0]
    rnd = build(tmp_path / "r", random_specs(80, seed=5))
    for method, k in (("components", None), ("average", None), ("mutual_knn", 3)):
        g = link.link(rnd, method, 0.0, k, gate(12.0))
        for x in np.unique(g):
            m = sorted((rnd.sightings[r] for r in np.flatnonzero(g == x)), key=lambda s: s["start_time"])
            reach = m[0]["end_time"]
            for s in m[1:]:
                assert s["start_time"] - reach <= 12.0
                reach = max(reach, s["end_time"])


def test_custom_gate_object(tmp_path):
    """A gate is any object with name, params and allowed(sightings); here: cameras c1 and c3 are never linked directly."""
    class NoC1C3:
        name, params = "no_c1_c3", {}

        def allowed(self, sightings):
            c = np.array([s["camera"] for s in sightings])
            return ~(((c[:, None] == "c1") & (c[None] == "c3")) | ((c[:, None] == "c3") & (c[None] == "c1")))
    v = unit(0, 5, 2)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, v[0]), ("S01", "c2", 1, 1, 10, v[1]), ("S01", "c3", 1, 1, 10, v[2])])
    assert link.link(idx, "components", 0.99, gate=NoC1C3()).tolist() == [0, 0, 0]  # 0-1 and 1-2 linked
    assert link.link(idx, "components", 0.9990, gate=NoC1C3()).tolist() == [0, 1, 2]  # only 0-2 (cos 2 deg) would pass


def test_unstorable_gate_is_refused_before_writing(tmp_path):
    """A custom gate that load_index() would reject is refused by write_linking() before any file is written."""
    class Transit:
        name, params = "transit", {}

        def allowed(self, sightings):
            return np.ones((len(sightings), len(sightings)), bool)
    v = unit(0, 5, 2)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, v[0]), ("S01", "c2", 1, 1, 10, v[1])])
    manifest = open(os.path.join(idx.path, "manifest.json")).read()
    g = link.link(idx, "components", 0.5, gate=Transit())
    for gate in (Transit(), type("G", (), dict(name="max_gap", params={"seconds": object()}, allowed=Transit.allowed))()):
        with pytest.raises(ValueError, match="cannot be stored"):
            link.write_linking(idx.path, g, "components", 0.5, gate=gate)
        assert open(os.path.join(idx.path, "manifest.json")).read() == manifest
        assert not os.path.exists(os.path.join(idx.path, index_mod.GROUPS_FILE))
        assert load_index(idx.path).groups is None
    linked = link.write_linking(idx.path, g, "components", 0.5, gate=link.MaxGapGate(30))  # a stock gate object is stored
    assert linked.manifest["linking"]["gate"] == dict(name="max_gap", params=dict(seconds=30.0))


def test_wrong_gate_parameters_raise_value_error(tmp_path):
    """A stored-form gate with wrong or missing parameter names raises ValueError (not TypeError) in make_gate(), link()
    and write_linking(), and write_linking() writes nothing."""
    v = unit(0, 5, 2)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, v[0]), ("S01", "c2", 1, 1, 10, v[1])])
    manifest = open(os.path.join(idx.path, "manifest.json")).read()
    for spec in (dict(name="max_gap", params=dict(secs=60)), dict(name="max_gap", params={}), dict(name="none", params=dict(seconds=3))):
        with pytest.raises(ValueError, match="takes the parameters"):
            link.make_gate(spec)
        with pytest.raises(ValueError, match="takes the parameters"):
            link.link(idx, "components", 0.5, gate=spec)
        with pytest.raises(ValueError, match="takes the parameters"):
            link.write_linking(idx.path, np.zeros(len(idx), np.int64), "components", 0.5, gate=spec)
        assert open(os.path.join(idx.path, "manifest.json")).read() == manifest
        assert not os.path.exists(os.path.join(idx.path, index_mod.GROUPS_FILE))


def test_scenarios_are_linked_separately_and_deterministically(tmp_path):
    specs = random_specs(30, seed=7, scen="S01") + [("S02",) + s[1:] for s in random_specs(30, seed=7)]
    specs = [(s[0], s[1], i + 1, *s[3:]) for i, s in enumerate(specs)]
    idx = build(tmp_path / "i", specs)
    for method, k in (("components", None), ("average", None), ("mutual_knn", 2)):
        g = link.link(idx, method, 0.3, k)
        assert not set(g[:30]) & set(g[30:])  # no group spans two scenarios
        assert same_partition(g[:30], g[30:])  # identical sightings in both scenarios: identical groups
        assert np.array_equal(g, link.link(idx, method, 0.3, k))
        first = [int(np.flatnonzero(g == x)[0]) for x in range(g.max() + 1)]
        assert first == sorted(first) and set(g) == set(range(g.max() + 1))


def test_bad_parameters(tmp_path):
    idx = build(tmp_path / "i", random_specs(5))
    for args, msg in ((("kmeans", 0.5), "unknown linking method"), (("components", float("nan")), "finite number"),
                      (("mutual_knn", 0.5), "needs k"), (("mutual_knn", 0.5, 0), "needs k"), (("average", 0.5, 3), "mutual_knn only")):
        with pytest.raises(ValueError, match=msg):
            link.link(idx, *args)
    with pytest.raises(ValueError, match="unknown time gate"):
        link.link(idx, "components", 0.5, gate=dict(name="transit", params={}))
    with pytest.raises(ValueError, match="seconds must be"):
        link.link(idx, "components", 0.5, gate=dict(name="max_gap", params=dict(seconds=-1)))


def test_names_agree_with_the_index_reader():
    assert tuple(link.METHODS) == index_mod.LINK_METHODS
    assert tuple(link.GATES) == index_mod.LINK_GATES
    assert tuple(suggest.GROUP_SCORES) == index_mod.GROUP_SCORES


# ---- storage and validation ----

def linked(tmp_path, n=40, **kw):
    idx = build(tmp_path / "idx", random_specs(n, seed=4))
    g = link.link(idx, "components", 0.5, gate=dict(name="max_gap", params=dict(seconds=30)))
    return link.write_linking(idx.path, g, "components", 0.5, gate=dict(name="max_gap", params=dict(seconds=30)), **kw), g


def test_write_load_remove(tmp_path):
    idx = build(tmp_path / "idx", random_specs(40, seed=4))
    assert idx.groups is None and "linking" not in idx.manifest
    before = json.load(open(tmp_path / "idx" / "manifest.json"))
    idx, g = linked(tmp_path, group_score="top3_mean")
    assert np.array_equal(idx.groups, g) and idx.groups.dtype == np.int64
    e = idx.manifest["linking"]
    assert e["method"] == "components" and e["params"] == dict(threshold=0.5) and e["similarity"] == "cosine"
    assert e["gate"] == dict(name="max_gap", params=dict(seconds=30.0)) and e["group_score"] == "top3_mean"
    assert e["groups"] == len(np.unique(g))
    assert {k: v for k, v in idx.manifest.items() if k != "linking"} == before  # nothing else changes
    stored = json.load(open(tmp_path / "idx" / "groups.json"))
    assert stored["linking"] == e and stored["groups"] == {s["sighting_id"]: int(x) for s, x in zip(idx.sightings, g)}
    k = link.write_linking(idx.path, link.link(idx, "mutual_knn", 0.4, 3), "mutual_knn", 0.4, 3)  # replaces the linking
    assert k.manifest["linking"]["params"] == dict(threshold=0.4, k=3) and k.manifest["linking"]["gate"] == dict(name="none", params={})
    r = link.remove_linking(idx.path)
    assert r.groups is None and "linking" not in r.manifest and not os.path.exists(tmp_path / "idx" / "groups.json")
    assert json.load(open(tmp_path / "idx" / "manifest.json")) == before


def test_rebuild_drops_the_linking(tmp_path):
    idx, _ = linked(tmp_path)
    write_index(idx.path, {k: v for k, v in idx.manifest.items() if k != "linking"}, idx.sightings, idx.embeddings,
                idx.box_rows, idx.box_offsets, {s["sighting_id"]: b"x" for s in idx.sightings})
    assert load_index(idx.path).groups is None and not os.path.exists(os.path.join(idx.path, "groups.json"))


def test_stray_groups_file_is_ignored(tmp_path):
    idx, _ = linked(tmp_path)
    m = {k: v for k, v in idx.manifest.items() if k != "linking"}
    json.dump(m, open(os.path.join(idx.path, "manifest.json"), "w"))  # as after an interrupted remove_linking
    assert load_index(idx.path).groups is None


def edit(path, name, fn):
    """Change a JSON file of the index in place with fn(obj) (its return value is ignored)."""
    f = os.path.join(path, name)
    obj = json.load(open(f))
    fn(obj)
    json.dump(obj, open(f, "w"))


def both(fn):
    """Apply fn to the linking entry of the manifest and of groups.json alike."""
    def go(path):
        edit(path, "manifest.json", lambda m: fn(m["linking"]))
        edit(path, "groups.json", lambda g: fn(g["linking"]))
    return go


@pytest.mark.parametrize("change, msg", [
    (lambda p: os.remove(os.path.join(p, "groups.json")), "groups.json is missing"),
    (lambda p: open(os.path.join(p, "groups.json"), "w").write("{oops"), "groups.json cannot be parsed"),
    (lambda p: edit(p, "groups.json", lambda g: g["linking"].update(groups=1)), "written for another linking"),
    (lambda p: edit(p, "manifest.json", lambda m: m.update(linking=[])), "linking must be an object"),
    (lambda p: edit(p, "manifest.json", lambda m: m["linking"].pop("gate")), "linking lacks gate"),
    (both(lambda e: e.update(method="kmeans")), "unknown linking method"),
    (both(lambda e: e.update(params={})), "finite threshold"),
    (both(lambda e: e["params"].update(k=3)), "linking parameters are invalid: k applies to mutual_knn only"),
    (both(lambda e: e.update(gate=dict(name="transit", params={}))), "known name"),
    (both(lambda e: e["gate"]["params"].update(seconds="30")), "linking parameters are invalid"),
    (both(lambda e: e.update(group_score="median")), "unknown group score"),
    (both(lambda e: e.update(groups=999)), "linking counts 999 groups"),
    (lambda p: edit(p, "groups.json", lambda g: g["groups"].pop(next(iter(g["groups"])))), r"cover exactly the sighting ids \(0 unknown, 1 missing\)"),
    (lambda p: edit(p, "groups.json", lambda g: g["groups"].update({k: str(v) for k, v in g["groups"].items()})), "must be integers"),
    (lambda p: edit(p, "groups.json", lambda g: g["groups"].update({k: v + 1 for k, v in g["groups"].items()})), "without gaps"),
])
def test_validation(tmp_path, change, msg):
    idx, _ = linked(tmp_path)
    change(idx.path)
    with pytest.raises(IndexFormatError, match=msg):
        load_index(idx.path)


def test_validation_of_the_constraint_and_scenarios(tmp_path):
    v = unit(0, 1, 2, 3)
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 50, v[0]), ("S01", "c1", 2, 40, 80, v[1]), ("S01", "c2", 1, 1, 50, v[2]),
                                 ("S02", "c2", 1, 1, 50, v[3])])
    link.write_linking(idx.path, np.array([0, 1, 2, 3]), "components", 0.5)
    edit(idx.path, "groups.json", lambda g: g["groups"].update({"S01_c1_000002": 0, "S01_c2_000001": 1, "S02_c2_000001": 2}))
    edit(idx.path, "groups.json", lambda g: g["linking"].update(groups=3))
    edit(idx.path, "manifest.json", lambda m: m["linking"].update(groups=3))
    with pytest.raises(IndexFormatError, match=r"group 0 holds two sightings of camera c1 whose frame ranges overlap"):
        load_index(idx.path)
    edit(idx.path, "groups.json", lambda g: g["groups"].update({"S01_c1_000002": 1, "S01_c2_000001": 2, "S02_c2_000001": 2}))
    with pytest.raises(IndexFormatError, match="group 2 holds sightings of two scenarios"):
        load_index(idx.path)
    edit(idx.path, "groups.json", lambda g: g["groups"].update({"S01_c2_000001": 0}))
    assert load_index(idx.path).groups.tolist() == [0, 1, 0, 2]


@pytest.mark.parametrize("breakage", ["missing", "mismatch", "corrupt"])
def test_a_broken_linking_can_be_removed_or_replaced(tmp_path, breakage):
    """An interrupted write (groups.json replaced, manifest not yet) or a lost groups.json makes the linking fail to
    validate; the index must still be repairable through the API and the command line."""
    idx, _ = linked(tmp_path)
    f = os.path.join(idx.path, "groups.json")

    def brk():
        if breakage == "missing":
            os.remove(f)
        elif breakage == "mismatch":
            edit(idx.path, "groups.json", lambda g: g["linking"]["params"].update(threshold=0.1))
        else:
            open(f, "w").write("{oops")
    brk()
    with pytest.raises(IndexFormatError):
        load_index(idx.path)
    plain = load_index(idx.path, linking=False)
    assert plain.groups is None and "linking" in plain.manifest
    assert link.remove_linking(idx.path).groups is None and not os.path.exists(f)
    link.write_linking(idx.path, link.link(plain, "average", 0.4), "average", 0.4)
    brk()
    k = link.write_linking(idx.path, link.link(plain, "components", 0.6), "components", 0.6)  # replaces the broken linking
    assert k.manifest["linking"]["method"] == "components" and np.array_equal(k.groups, link.link(plain, "components", 0.6))
    brk()
    link.main(["--index", idx.path, "--remove"])
    assert load_index(idx.path).groups is None
    open(f, "w").write("{oops")  # a stray groups.json without a manifest entry is ignored, then replaced
    assert load_index(idx.path).groups is None
    link.main(["--index", idx.path, "--threshold", "0.5"])
    assert load_index(idx.path).manifest["linking"]["params"] == dict(threshold=0.5)


def test_index_without_sightings(tmp_path):
    idx = build(tmp_path / "i", [("S01", "c1", 1, 1, 10, [1.0, 0.0])])
    empty = write_index(str(tmp_path / "e"), dict(idx.manifest, counts=dict(sightings=0, boxes=0)), [], np.zeros((0, 2), np.float32),
                        np.zeros((0, 6), np.float32), np.zeros(1, np.int64), {})
    e = load_index(empty)
    g = link.link(e, "average", 0.5)
    assert g.shape == (0,) and g.dtype == np.int64
    e = link.write_linking(empty, g, "average", 0.5)
    assert e.manifest["linking"]["groups"] == 0 and link.summary(e) == dict(sightings=0, groups=0, singletons=0, largest=0,
                                                                            sightings_per_group_mean=0.0, groups_with_several_cameras=0)


def test_write_linking_checks_its_input(tmp_path):
    idx = build(tmp_path / "i", random_specs(5))
    with pytest.raises(ValueError, match="groups must be integers of shape"):
        link.write_linking(idx.path, np.zeros(4, int), "components", 0.5)
    with pytest.raises(ValueError, match="without gaps"):
        link.write_linking(idx.path, np.array([0, 0, 2, 2, 1]) + 1, "components", 0.5)
    with pytest.raises(ValueError, match="unknown group score"):
        link.write_linking(idx.path, np.zeros(5, int), "components", 0.5, group_score="median")
    idx2 = build(tmp_path / "j", [("S01", "c1", 1, 1, 50, [1, 0]), ("S01", "c1", 2, 10, 60, [0, 1])])
    with pytest.raises(ValueError, match="overlap"):  # one group for both sightings violates the constraint
        link.write_linking(idx2.path, np.zeros(2, int), "components", 0.5)
    assert load_index(idx2.path).groups is None and not os.path.exists(os.path.join(idx2.path, "groups.json"))


def test_command_line(tmp_path, capsys):
    idx = build(tmp_path / "idx", random_specs(30, seed=6))
    link.main(["--index", idx.path, "--method", "average", "--threshold", "0.4", "--max-gap", "60", "--group-score", "mean"])
    out = json.loads(capsys.readouterr().out)
    loaded = load_index(idx.path)
    assert out["linking"] == loaded.manifest["linking"] and out["summary"]["groups"] == loaded.manifest["linking"]["groups"]
    assert np.array_equal(loaded.groups, link.link(loaded, "average", 0.4, gate=dict(name="max_gap", params=dict(seconds=60))))
    link.main(["--index", idx.path, "--remove"])
    assert load_index(idx.path).groups is None
    for bad in (["--method", "components"], ["--method", "mutual_knn", "--threshold", "0.5"], ["--threshold", "0.5", "--max-gap", "-3"]):
        with pytest.raises(SystemExit):
            link.main(["--index", idx.path, *bad])


def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pairs = {(x, y) for x, y in zip(a.tolist(), b.tolist())}
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))
