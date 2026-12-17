"""The command line (errors that name the option to fix) and the construction of the Gradio app around a stand-in
Searcher; no model is loaded and no server is started."""
import json
import os
import threading
import time

import gradio as gr
import numpy as np
import pytest
from conftest import Q, SIGHTINGS, make_index, make_linked
from PIL import Image

import app
import playback
import session as ss
from vehicle_search.index import load_index, sighting_id

IDS = [sighting_id(s, c, t) for s, c, t, *_ in SIGHTINGS]


def test_parse_args_errors(tmp_path, capsys):
    idx = make_index(tmp_path / "idx")
    with pytest.raises(SystemExit):
        app.parse_args(["--index", str(tmp_path / "missing")])
    assert "--index: no index at" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        app.parse_args(["--index", idx.path, "--checkpoint", str(tmp_path / "none.pt")])
    assert "--checkpoint: file not found" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        app.parse_args(["--index", idx.path, "--dataset", str(tmp_path / "nodata")])
    assert "--dataset: directory not found" in capsys.readouterr().err
    _, args = app.parse_args(["--index", idx.path])
    assert (args.host, args.port, args.device, args.checkpoint, args.dataset) == ("127.0.0.1", 7860, "auto", None, None)


def test_finetuned_index_needs_the_checkpoint(tmp_path, capsys):
    ap, args = app.parse_args(["--index", make_index(tmp_path / "idx").path])
    with pytest.raises(SystemExit):
        app.load_searcher(ap, args)
    assert "--checkpoint: the index was built with the fine-tuned embedder (checkpoint ft.pt" in capsys.readouterr().err


def test_invalid_index_is_reported(tmp_path, capsys):
    idx = make_index(tmp_path / "idx", embedder={"name": "siglip2_b_256"})
    (tmp_path / "idx" / "sightings.json").write_text("[]")
    ap, args = app.parse_args(["--index", idx.path])
    with pytest.raises(SystemExit):
        app.load_searcher(ap, args)
    assert "--index: unusable index at" in capsys.readouterr().err


def test_a_file_that_is_no_checkpoint_is_reported(tmp_path, capsys, monkeypatch):
    def fail(manifest, checkpoint, device):
        raise RuntimeError(f"{checkpoint} is not a checkpoint")

    monkeypatch.setattr("vehicle_search.search._load_embedder", fail)  # the embedder loader of Searcher
    (tmp_path / "x.pt").write_text("text")
    ap, args = app.parse_args(["--index", make_index(tmp_path / "idx").path, "--checkpoint", str(tmp_path / "x.pt")])
    with pytest.raises(SystemExit):
        app.load_searcher(ap, args)
    assert "cannot load the embedder of the index: RuntimeError:" in capsys.readouterr().err


def test_editor_photo_and_camera_choices(idx):
    im = Image.new("RGBA", (40, 30))
    assert app.editor_photo(None) is None
    assert app.editor_photo({"background": None, "layers": [], "composite": im}) is None  # canvas without a photo
    out = app.editor_photo({"background": im, "layers": [], "composite": im})
    assert out.mode == "RGB" and out.size == (40, 30)
    assert app.cameras_of(idx.manifest, "S02") == ["All cameras", "c006"]
    assert app.cameras_of(idx.manifest, None) == ["All cameras", "c006", "c010", "c011", "c012", "c013"]


class StandIn:
    """What build() uses of a Searcher: the index and embed()."""

    def __init__(self, index):
        self.index = index

    def embed(self, image):
        return Q  # the embedding of every photo


def test_build(idx):
    blocks = app.build(StandIn(idx))
    assert isinstance(blocks, gr.Blocks)
    assert ".vs-card" in app.css() and "--vs-accent" in app.css()
    assert isinstance(app.theme(), gr.themes.Base)


def handlers(blocks):
    """The Python functions of the app's events by name -> [BlockFunction]."""
    out = {}
    for f in blocks.fns.values():
        if f.fn is not None:
            out.setdefault(f.name, []).append(f)
    return out


@pytest.fixture
def built(idx, tmp_path):
    return app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"))


def test_clear_empties_the_editor_with_an_editor_value(built, idx):  # item 1: None clears the editor only once
    s = ss.search(ss.Session(), idx, Q, "data:x", ss.Options(top_k=3))
    (f,) = handlers(built)["on_clear"]
    out = f.fn(s)
    assert out[0] == app.EMPTY_EDITOR == {"background": None, "layers": [], "composite": None} and ss.view(s) == "empty"
    assert out[-1] == s.clears == 1  # the page's count of clears
    (remove,) = handlers(built)["on_remove"]  # the x under the photo
    assert remove.fn(s)[0] == app.EMPTY_EDITOR


def test_camera_filter_listens_to_change(built):  # item 2: Backspace fires change, not input
    (f,) = handlers(built)["on_cameras"]
    assert [t[1] for t in f.targets] == ["change"]
    s = ss.Session()
    assert f.fn("S05", [ss.ALL_CAMERAS], 10, 0.0, s) == (gr.skip(),) * 6  # unchanged (the echo of an update): no work


def test_state_events_run_one_at_a_time(built):  # item 3: one queue for everything that touches the session
    state = [b for b in built.blocks.values() if isinstance(b, gr.State)]
    touching = [f for f in built.fns.values() if f.fn is not None and any(b in state for b in f.inputs + f.outputs)]
    assert {f.name for f in touching} == {"on_search", "on_clear", "on_action", "on_scenario", "on_cameras", "on_options",
                                          "on_prepare", "on_example", "on_example_photo", "on_photo", "on_upload",
                                          "on_remove"}
    assert all(f.concurrency_id == "session" and f.concurrency_limit == 1 for f in touching if f.name != "on_prepare")
    # each change of the photo is sent when it happens, so that it cannot reach the queue after a later Clear
    assert next(f for f in touching if f.name == "on_photo").trigger_mode == "multiple"
    # the video of a timeline is prepared outside that queue (after Clear and after the clicks of both HTML parts): it
    # reads the session and writes only the Timeline tab, so that the encoding holds up no other event
    prep = [f for f in touching if f.name == "on_prepare"]
    assert len(prep) == 3 and all(f.concurrency_id == "video" and f.concurrency_limit is None and not set(f.outputs) & set(state)
                                  for f in prep)


def test_a_failed_option_change_warns_and_keeps_the_session(built, idx):  # item 4
    s = ss.search(ss.Session(), idx, Q, "data:x", ss.Options(top_k=3))
    before = (s.options, s.result)
    f = [g for g in handlers(built)["on_options"] if g.targets[0][1] == "change"][0]
    with pytest.warns(UserWarning, match="Not applied: camera c006 is not in the index"):
        out = f.fn("S05", ["c006"], 5, 0.0, s)
    assert (s.options, s.result) == before and "vs-state-results" in out[0]


def test_slider_values_are_clamped():  # item 5
    assert app.clamp(100, 1, 50) == 50 and isinstance(app.clamp(100, 1, 50), app.Replaced)
    assert app.clamp(2, 0, 1) == 1.0 and isinstance(app.clamp(2, 0, 1), app.Replaced)
    assert app.clamp("0.5", 0, 1) == 0.5 and not isinstance(app.clamp(0.5, 0, 1), app.Replaced)
    assert app.clamp("", 1, 50) is None and app.clamp(None, 1, 50) is None and app.clamp(float("nan"), 0, 1) is None
    slider = app.Slider(1, 50, value=10, step=1, render=False)
    assert slider.preprocess(100) == 50 and slider.preprocess(None) is None and slider.get_block_name() == "slider"
    copy = type(slider)(**slider.recover_kwargs(slider.get_config()))  # how Gradio rebuilds it for a session
    assert copy.preprocess(100) == 50 and copy.preprocess("") is None


def test_out_of_range_slider_input_is_put_back(built, idx):  # item 5: the applied value goes back into the box
    s = ss.search(ss.Session(), idx, Q, "data:x", ss.Options(top_k=3, threshold=0.0))
    f = [g for g in handlers(built)["on_options"] if g.targets[0][1] == "change"][0]
    out = f.fn("S05", [], app.Replaced(50), None, s)  # 100 typed (clamped to 50), threshold box emptied
    assert s.options.top_k == 50 and s.options.threshold == 0.0
    assert out[3] == gr.update(value=50) and out[4] == gr.update(value=0.0)
    out = f.fn("S05", [], 7, 0.0, s)
    assert s.options.top_k == 7 and out[3] == gr.skip() and out[4] == gr.skip()


def edit_manifest(path, **changes):
    p = os.path.join(path, "manifest.json")
    with open(p) as f:
        m = json.load(f)
    m.update(changes)
    with open(p, "w") as f:
        json.dump(m, f)


def test_manifests_the_screen_cannot_show(tmp_path, capsys):  # items 5 and 6
    for i, changes in enumerate([dict(threshold=1.5), dict(threshold=-0.2), dict(scenarios=[]),
                                 dict(cameras=[{"camera": "c010"}])]):
        idx = make_index(tmp_path / f"idx{i}")
        edit_manifest(idx.path, **changes)
        ap, args = app.parse_args(["--index", idx.path])
        with pytest.raises(SystemExit):
            app.load_searcher(ap, args)
        assert "--index: unusable index at" in capsys.readouterr().err
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        app.check_manifest(dict(scenarios=["S05"], cameras=[], threshold=1.5))


def test_counts_without_cameras(tmp_path):  # item 6: only counts.sightings is guaranteed
    idx = make_index(tmp_path / "idx", embedder={"name": "siglip2_b_256"})
    edit_manifest(idx.path, counts=dict(sightings=9))
    idx = load_index(idx.path)
    assert isinstance(app.build(StandIn(idx)), gr.Blocks)
    assert "5 cameras" in app.render.header(idx.manifest) and "Re-ID: SigLIP2-B 256" in app.render.header(idx.manifest)


def test_search_uses_the_session_options_and_drops_a_search_from_before_a_clear(built):  # item 3
    photo = {"background": Image.new("RGB", (40, 30)), "layers": [], "composite": Image.new("RGB", (40, 30))}
    (f,) = handlers(built)["on_search"]
    s = ss.Session(options=ss.Options(top_k=3))  # an option change applied before the search's request arrived
    out = f.fn(photo, 0, s)
    assert ss.view(s) == "results" and len(ss.listed(s)) == 3 and "vs-state-results" in out[0]
    (c,) = handlers(built)["on_clear"]
    c.fn(s)
    assert f.fn(photo, 0, s) == (gr.skip(), gr.skip(), s) and ss.view(s) == "empty"  # clicked before the clear
    f.fn(photo, 1, s)
    assert ss.view(s) == "results" and s.current.id == 2
    with pytest.warns(UserWarning, match="Upload a photo"):
        f.fn(app.EMPTY_EDITOR, 1, s)


def click(f, s, action, sid=None):
    return f.fn(s, gr.EventData(None, {"action": action, "id": sid}))


def test_timeline_clicks(tmp_path):
    """Clicks on the Timeline tab go through on_action, like the cards of the Search tab: choose a suggestion, open a
    sighting (its supporting frames decoded once), confirm, remove, change, back, and the switch to the Search tab."""
    linked = make_linked(tmp_path / "linked")
    built = app.build(StandIn(linked), dataset_root=str(tmp_path / "no-dataset"))
    fs = handlers(built)["on_action"]
    tabs = next(b for b in built.blocks.values() if isinstance(b, gr.Tabs))
    assert len(fs) == 2 and all(f.outputs[-1] is tabs and f.concurrency_id == "session" for f in fs)  # results, timeline
    f = fs[0]
    photo = {"background": Image.new("RGB", (40, 30)), "layers": [], "composite": Image.new("RGB", (40, 30))}
    s = ss.Session(options=ss.Options(top_k=3, scenario="S05"))
    handlers(built)["on_search"][0].fn(photo, 0, s)
    out = click(f, s, "use", "x")  # not a group id: ignored
    assert s.chosen is None and len(out) == 4 and out[3] == gr.skip() and "Suggested timelines" in out[1]
    out = click(f, s, "use", "0")
    assert s.chosen.group == 0 and "Cross-camera timeline" in out[1] and out[2] is s
    out = click(f, s, "open", IDS[5])
    assert s.opened == IDS[5] and "Supporting frames are not available" in out[1] and s.opened_frames[0] == IDS[5]
    cache = s.opened_frames
    click(f, s, "confirm", IDS[5])  # a sighting that is not listed on the Search tab
    assert ss.Confirmation(IDS[5], 1) in s.confirmed and s.opened_frames is cache  # decoded once per opened sighting
    out = click(f, s, "reject", IDS[2])  # Remove: also leaves the Search list
    assert IDS[2] not in ss.listed(s) and IDS[2] in s.rejected and f'data-id="{IDS[2]}"' not in out[0]
    click(f, s, "confirm-all")
    assert {c.sighting_id for c in s.confirmed} == {IDS[0], IDS[5]}
    click(f, s, "close")
    assert s.opened is None
    out = click(f, s, "change")
    assert ss.timeline_view(s) == "list" and "Back to timeline" in out[1]
    assert ss.timeline_view(s) == "list" and click(f, s, "back")[1].count("vs-tl-timeline") == 1
    for a in ("goto-search", "add"):
        assert click(f, s, a)[3] == gr.update(selected="search")


# ---- playback ----

def tiny_clip(c, path, settings, stop, progress):
    """Stands in for playback.make_clip: a real H.264 clip of the sighting's length, of black frames."""
    frames = (np.zeros((settings.height, settings.width, 3), np.uint8) for _ in range(c.frames))
    return playback.encode(frames, path, c.fps, settings, stop, progress)


def playing_app(tmp_path, make=tiny_clip, workers=2):
    linked = make_linked(tmp_path / "linked")
    m = playback.Maker(str(tmp_path / "video"), "test", playback.Settings(width=64, height=36), workers=workers, make=make)
    built = app.build(StandIn(linked), dataset_root=str(tmp_path / "no-dataset"), maker=m)
    photo = {"background": Image.new("RGB", (40, 30)), "layers": [], "composite": Image.new("RGB", (40, 30))}
    s = ss.Session(options=ss.Options(top_k=3, scenario="S05"))
    handlers(built)["on_search"][0].fn(photo, 0, s)
    f = handlers(built)["on_action"][1]
    click(f, s, "use", "0")
    return built, m, s, f, handlers(built)["on_prepare"][0].fn


def test_play_prepares_the_video_outside_the_session_queue(tmp_path):
    """Play shows the preparing state and starts the clips at once; on_prepare (after the click, in its own queue)
    reports the progress and shows the joined video; playing again uses the kept video; Remove during playback joins
    the kept clips of the other rows (no clip encoded again); Confirm keeps the video; Change suggestion stops."""
    built, m, s, f, prepare = playing_app(tmp_path)
    out = click(f, s, "play")
    assert "vs-player-card is-preparing" in out[1] and ss.playback_view(s) == "preparing"
    assert len(m.jobs) + m.made == 3  # the clips are being made from the click on
    outs = list(prepare(s))
    assert ss.playback_view(s) == "playing" and "<video" in outs[-1] and m.made == 3 and m.joins == 1
    v = s.playback.video
    assert v["url"].startswith("/gradio_api/file=") and os.path.isfile(v["url"].split("file=", 1)[1].replace("%20", " "))
    assert [c["sid"] for c in v["clips"]] == [IDS[0], IDS[2], IDS[5]] and [c["start"] for c in v["clips"]] == [0.0, 1.2, 2.4]
    assert list(prepare(s)) == [gr.skip()]  # nothing more to prepare
    click(f, s, "stop")
    assert s.playback is None
    out = click(f, s, "play")  # the kept video: playing at once
    assert "<video" in out[1] and s.playback.video["key"] == v["key"] and m.made == 3 and m.joins == 1
    key = v["key"]
    click(f, s, "confirm", IDS[2])
    assert s.playback.video["key"] == key  # a status changed: the same video
    out = click(f, s, "reject", IDS[2])
    assert "The timeline changed" in out[1]
    list(prepare(s))
    assert [c["sid"] for c in s.playback.video["clips"]] == [IDS[0], IDS[5]] and m.made == 3 and m.joins == 2
    click(f, s, "change")
    assert s.playback is None
    m.close()


def test_cancel_lets_go_of_the_queued_clips(tmp_path):
    gate = threading.Event()

    def held(c, path, settings, stop, progress):
        gate.wait(10)
        return tiny_clip(c, path, settings, stop, progress)

    built, m, s, f, prepare = playing_app(tmp_path, held, workers=1)
    click(f, s, "play")
    assert sorted(m.state(j.clip)[0] for j in m.jobs.values()) == ["preparing", "waiting", "waiting"]
    click(f, s, "stop")  # Cancel: the queued clips are dropped, the one being made is finished and kept
    assert sorted(m.state(j.clip)[0] for j in m.jobs.values()) == ["preparing"]
    gate.set()
    t = time.time()
    while m.made < 1 and time.time() - t < 10:
        time.sleep(0.02)
    assert m.made == 1
    m.close()


def test_a_video_that_cannot_be_made_is_reported(tmp_path):
    built, m, s, f, prepare = playing_app(tmp_path, make=playback.make_clip)  # the dataset is missing
    click(f, s, "play")
    outs = list(prepare(s))
    assert ss.playback_view(s) == "failed" and "The video cannot be prepared" in outs[-1]
    assert "video not found" in s.playback.error and "--dataset" in s.playback.error
    m.close()


def gated(gate):
    def make(c, path, settings, stop, progress):
        gate.wait(10)
        return tiny_clip(c, path, settings, stop, progress)
    return make


def test_prepare_shows_the_tab_again_after_a_stop(tmp_path):
    """Stop (in the session's queue) ends the preparation; on_prepare then shows the tab once more as it is, so that a
    render of the preparing state made just before the stop cannot be the last one shown."""
    gate = threading.Event()
    built, m, s, f, prepare = playing_app(tmp_path, gated(gate), workers=1)
    click(f, s, "play")
    gen = prepare(s)
    assert "vs-player-card is-preparing" in next(gen)
    click(f, s, "stop")
    last = next(gen)
    assert "vs-player-card" not in last and 'data-action="play"' in last
    with pytest.raises(StopIteration):
        next(gen)
    gate.set()
    m.close()


def test_prepare_only_reads_the_session(tmp_path):
    """on_prepare runs outside the session's queue: it shows the supporting frames of an opened sighting only when they
    are cached, and neither decodes them nor writes the session's caches."""
    gate = threading.Event()
    built, m, s, f, prepare = playing_app(tmp_path, gated(gate), workers=2)
    click(f, s, "play")
    click(f, s, "open", IDS[2])  # opened while the video is prepared: decoded in the session's queue
    assert s.opened == IDS[2] and s.opened_frames[0] == IDS[2]
    s.opened_frames = s.frames = None  # as if they were not decoded yet
    gen = prepare(s)
    first = next(gen)
    assert s.opened_frames is None and s.frames is None
    assert 'class="vs-panel vs-detail vs-tl-detail"' in first and "Supporting frames are not available" not in first
    s.opened_frames = (IDS[2], "kept in the cache")
    gate.set()
    rest = list(gen)
    assert ss.playback_view(s) == "playing" and "Supporting frames are not available: kept in the cache" in rest[-1]
    assert s.opened_frames == (IDS[2], "kept in the cache") and s.frames is None
    m.close()


# ---- example photos ----

def example_dir(path, cameras=("c010", "c011", "c012")):
    """An examples directory like examples/: a small JPEG per camera of S05 and examples.json."""
    path.mkdir()
    items = []
    for i, c in enumerate(cameras):
        name = f"s05_{c}_{i + 1}.jpg"
        Image.new("RGB", (40 + i, 30), (200, 20 * i, 0)).save(path / name)
        items.append(dict(file=name, scenario="S05", camera=c, vehicle=i + 1, frame=10, box=[1, 2, 30, 20], size=[40 + i, 30],
                          why="test"))
    (path / "examples.json").write_text(json.dumps(dict(scenario="S05", examples=items)))
    return str(path)


def test_examples_only_for_an_index_with_their_scenario_and_cameras(idx, tmp_path):
    ex = app.load_examples(idx.manifest, example_dir(tmp_path / "ex"))
    assert [(e["id"], e["camera"]) for e in ex] == [("s05_c010_1", "c010"), ("s05_c011_2", "c011"), ("s05_c012_3", "c012")]
    assert all(os.path.isabs(e["path"]) and os.path.isfile(e["path"]) for e in ex)
    assert app.load_examples(idx.manifest, example_dir(tmp_path / "other", ("c010", "c099"))) == []  # a camera not indexed
    assert app.load_examples(idx.manifest, str(tmp_path / "missing")) == []
    bad = tmp_path / "bad"
    example_dir(bad)
    (bad / "examples.json").write_text(json.dumps(dict(examples=[{"file": "s05_c010_1.jpg", "scenario": "S05"}])))
    assert app.load_examples(idx.manifest, str(bad)) == []  # an entry without a camera: no examples, no error
    (bad / "examples.json").write_text("[1, 2]")
    assert app.load_examples(idx.manifest, str(bad)) == []
    # the committed examples are cut from S05 cameras that the synthetic index (c010 to c013) does not hold all of
    assert app.load_examples(idx.manifest) == []
    built = app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"), examples_dir=str(tmp_path / "missing"))
    gallery = next(b for b in built.blocks.values() if getattr(b, "elem_id", None) == "vs-examples")
    assert gallery.visible is False and gallery.value == ""
    assert "Upload a photo to start" in next(b for b in built.blocks.values() if getattr(b, "elem_id", None) == "vs-results").value


def test_pick_upload_remove_and_clear(idx, tmp_path):
    """Picking an example puts its photo into the panel, marks its tile and searches at once; an upload, the remove
    button under the photo and Clear drop the selection; picking another example is a new search."""
    d = example_dir(tmp_path / "ex")
    built = app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"), examples_dir=d)
    h = handlers(built)
    gallery = next(b for b in built.blocks.values() if getattr(b, "elem_id", None) == "vs-examples")
    assert gallery.visible is True and gallery.value.count('data-action="example"') == 3
    assert "Upload a photo or pick an example" in next(b for b in built.blocks.values() if getattr(b, "elem_id", None) == "vs-results").value
    (pick,) = h["on_example"]
    (put,) = h["on_example_photo"]  # after the pick: its photo into the editor
    assert pick.concurrency_id == put.concurrency_id == "session" and len(pick.outputs) == 7
    s = ss.Session(options=ss.Options(top_k=3))
    out = click(pick, s, "example", "s05_c011_2")
    caption, help_, gal, results, timeline, state, clears = out
    assert put.fn(s) == os.path.join(d, "s05_c011_2.jpg") and state is s and clears == s.clears == 1
    assert "Example · camera c011" in caption and "41 × 30" in caption and "own sighting in c011 ranks first" in help_
    assert gal.count("is-selected") == 1 and 'is-selected" data-action="example" data-id="s05_c011_2"' in gal
    assert s.example == "s05_c011_2" and s.current.example == "c011" and "vs-state-results" in results and "Example · c011" in timeline
    assert click(pick, s, "example", "nope") == (gr.skip(),) * 6 + (1,)  # not an example: nothing happens
    editor = {"background": Image.new("RGB", (41, 30)), "layers": [], "composite": Image.new("RGB", (41, 30))}
    (change,) = h["on_photo"]
    caption, help_, gal = change.fn(editor, s)  # the editor's change after the pick keeps the selection
    assert "Example · camera c011" in caption and "is-selected" in gal
    (upload,) = h["on_upload"]
    own = Image.open(os.path.join(d, "s05_c011_2.jpg")).convert("RGB")
    # the editor's upload events for the pick itself: one with the example's file, one with the photo it held before
    assert upload.fn({"background": own, "layers": [], "composite": own}, False, s) == (gr.skip(),) * 3
    assert upload.fn(editor, True, s) == (gr.skip(),) * 3 and s.example == "s05_c011_2"
    caption, help_, gal = upload.fn({**editor, "composite": Image.new("RGB", (50, 40))}, False, s)
    assert s.example is None and "Photo to search" in caption and "50 × 40" in caption and "is-selected" not in gal
    assert "Crop the photo closely" in help_ and ss.view(s) == "results"  # the results of the example stay
    assert put.fn(s) == gr.skip()  # an upload made while the example was searched keeps its photo
    (search,) = h["on_search"]
    search.fn(editor, s.clears, s)
    assert s.current.id == 2 and s.current.example is None  # the uploaded photo is not an example
    click(pick, s, "example", "s05_c010_1")
    own = Image.open(os.path.join(d, "s05_c010_1.jpg")).convert("RGB")
    caption, _, _ = change.fn({"background": own, "layers": [], "composite": own.crop((0, 0, 20, 30))}, s)
    assert s.example == "s05_c010_1" and "Example · camera c010" in caption and "20 × 30" in caption  # a crop keeps it
    (remove,) = h["on_remove"]
    out = remove.fn(s)
    assert out[0] == app.EMPTY_EDITOR and "is-empty" in out[1] and "is-selected" not in out[3] and s.example is None
    click(pick, s, "example", "s05_c012_3")
    assert s.current.id == 4 and s.example == "s05_c012_3"  # picking another example is a new query
    (clear,) = h["on_clear"]
    out = clear.fn(s)
    assert out[0] == app.EMPTY_EDITOR and "is-selected" not in out[3] and "Crop the photo closely" in out[2]
    assert s.example is None and out[-1] == s.clears and "Upload a photo or pick an example" in out[4]
    assert change.fn(app.EMPTY_EDITOR, s)[0] == app.render.photo_caption(None)


def test_a_failed_pick_marks_no_tile(idx, tmp_path):
    built = app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"), examples_dir=example_dir(tmp_path / "ex"))
    (pick,) = handlers(built)["on_example"]
    s = ss.Session(options=ss.Options(scenario="S05", cameras=("c006",)))  # options the index does not have
    with pytest.warns(UserWarning, match="Not applied"):
        first = click(pick, s, "example", "s05_c010_1")
    with pytest.warns(UserWarning, match="Not applied"):
        second = click(pick, s, "example", "s05_c010_1")
    assert s.example is None and s.current is None and "is-selected" not in first[2]
    assert first[2] != second[2]  # a new gallery each time, so that the page drops the tile it marked at the click


def test_a_change_from_before_a_clear_is_ignored(idx, tmp_path):
    """The editor can send a change with the photo it held before after the server empties it: while the panel holds
    no photo (after Clear or the remove button) such a change is ignored; an upload shows its photo whichever of its
    upload and change events comes first."""
    built = app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"), examples_dir=example_dir(tmp_path / "ex"))
    h = handlers(built)
    (upload,), (change,), (search,), (clear,), (remove,) = (h[n] for n in ("on_upload", "on_photo", "on_search", "on_clear",
                                                                          "on_remove"))
    old = {"background": Image.new("RGB", (795, 442)), "layers": [], "composite": Image.new("RGB", (795, 442))}
    new = {"background": Image.new("RGB", (50, 40)), "layers": [], "composite": Image.new("RGB", (50, 40))}
    s = ss.Session(options=ss.Options(top_k=3))
    assert "795 × 442" in upload.fn(old, False, s)[0] and "795 × 442" in change.fn(old, s)[0]
    search.fn(old, s.clears, s)
    assert "is-empty" in clear.fn(s)[1] and not s.holds_photo
    assert change.fn(old, s) == (gr.skip(),) * 3  # the late change with the removed photo, after the Clear
    assert change.fn(new, s) == (gr.skip(),) * 3  # a new upload whose change comes before its upload event
    assert "50 × 40" in upload.fn(new, False, s)[0] and "50 × 40" in change.fn(new, s)[0]  # then the upload, a crop
    assert change.fn(app.EMPTY_EDITOR, s)[0] == app.render.photo_caption(None) and not s.holds_photo  # the editor's removal
    upload.fn(new, False, s)
    remove.fn(s)
    assert not s.holds_photo and change.fn(new, s) == (gr.skip(),) * 3  # the remove button under the photo
    click(h["on_example"][0], s, "example", "s05_c010_1")
    assert h["on_example_photo"][0].fn(s).endswith("s05_c010_1.jpg") and s.holds_photo  # the photo of a pick
    assert "Example · camera c010" in change.fn(new, s)[0]


def test_is_example(tmp_path):
    d = example_dir(tmp_path / "ex")
    e = dict(path=os.path.join(d, "s05_c010_1.jpg"))
    im = Image.open(e["path"]).convert("RGB")
    assert app.is_example({"background": im}, e)
    near = Image.fromarray(np.clip(np.asarray(im, np.int16) + 1, 0, 255).astype(np.uint8))  # decoded a little differently
    assert app.is_example({"background": near}, e)
    assert not app.is_example({"background": Image.new("RGB", im.size, (0, 0, 255))}, e)  # another photo of the same size
    assert not app.is_example({"background": im.crop((0, 0, 20, 20))}, e)
    assert not app.is_example({"background": None}, e) and not app.is_example(None, e) and not app.is_example({"background": im}, None)


def test_a_search_clicked_before_a_pick_is_dropped(idx, tmp_path):
    built = app.build(StandIn(idx), dataset_root=str(tmp_path / "no-dataset"), examples_dir=example_dir(tmp_path / "ex"))
    h = handlers(built)
    s = ss.Session(options=ss.Options(top_k=3))
    clicks = s.clears  # the page's count when Search is clicked
    click(h["on_example"][0], s, "example", "s05_c010_1")  # the pick reaches the server before the search's request
    photo = {"background": Image.new("RGB", (40, 30)), "layers": [], "composite": Image.new("RGB", (40, 30))}
    assert h["on_search"][0].fn(photo, clicks, s) == (gr.skip(), gr.skip(), s)
    assert s.current.id == 1 and s.current.example == "c010"
