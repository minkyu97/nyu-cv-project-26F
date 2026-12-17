"""Vehicle search demo (Gradio): one photo of a vehicle -> ranked candidate sightings of an index, or "Not found".

  uv run python app.py --index ../vehicle_search/cache/indexes/s05_default --device cpu
  uv run python app.py --index ../vehicle_search/cache/indexes/s05_finetuned --checkpoint <file>.pt
  uv run python app.py --index <final S05 index> --checkpoint <file>.pt --time-prior range

The Search tab lists the candidate sightings of a photo, uploaded or picked from the example photos (examples/, made
by select_examples.py); the Timeline tab shows the suggested timelines of the query, places its confirmed and suggested
sightings on synchronized time, and plays the footage of the timeline. Scoring, ranking and suggestions are done by
vehicle_search (search.score, search.search_embedding, suggest.suggest, sighting_frames); this module only wires them to
the screen. Session state and its transitions are in session.py, the HTML in render.py, the video of a timeline in
playback.py and its player in player.js, the styles in tokens.css and style.css. --time-prior range re-links the
loaded index at start with the camera-pair travel-time prior (vehicle_search.range_prior, the time gate `range` of
vehicle_search.link) for the suggested timelines.
"""
import argparse
import atexit
import inspect
import itertools
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no network at run time
if "GRADIO_TEMP_DIR" not in os.environ:  # uploaded photos and editor images of this run only, removed at exit
    os.environ["GRADIO_TEMP_DIR"] = tempfile.mkdtemp(prefix="vehicle-search-demo-")
    atexit.register(shutil.rmtree, os.environ["GRADIO_TEMP_DIR"], True)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import playback  # noqa: E402
import render  # noqa: E402
import session as ss  # noqa: E402
from icons import css_url  # noqa: E402
from vehicle_search import config, link, range_prior  # noqa: E402
from vehicle_search.index import load_index  # noqa: E402
from vehicle_search.search import Searcher, sighting_frames  # noqa: E402

HERE = Path(__file__).resolve().parent
FRAMES, FRAME_SIDE, PHOTO_SIDE, THUMB_SIDE = 3, 640, 512, 96  # frames per sighting; longest side of the images (px)
TOP_K, TOP_K_MAX = 10, 50
FONTS = ("Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif")
MONO = ("ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace")
EXAMPLES = HERE / "examples"  # example photos of the Search tab and examples.json (select_examples.py)
EMPTY_EDITOR = {"background": None, "layers": [], "composite": None}  # Gradio 6.33 clears the editor once only with None
STATE = dict(concurrency_id="session", concurrency_limit=1)  # events on the session state: one at a time, in arrival order
VIDEO = playback.Settings()  # 960 x 540, CRF 26, x264 veryfast (README, Section 5)
VIDEO_WORKERS = max(1, min(2, (os.cpu_count() or 2) // 2))  # clips made at once, shared by all sessions (README, Section 5)
POLL = 0.3  # s between two looks at the progress of a video being prepared
TIME_PRIORS = ("off", "range")  # --time-prior: the stored linking, or a re-linking with the camera-pair travel-time prior
# Two client-side steps around Gradio's ImageEditor (selected by position, so independent of the interface language):
# after an upload, open the crop tool (the image tool, first tool button, then its last sub-tool, Crop); after any change
# of the photo (a confirmed crop above all), fit the photo to the view ("Fit to screen", first entry of the zoom menu),
# which the editor does not do by itself after a crop. The photo of a picked example is set by the server; the editor
# then opens its crop tool over the whole photo and fires its upload event as for an upload (twice when it held a photo
# before). A click on a tile sets window.vsPicked, and any action of the user in the editor (pointer, key, drop, paste)
# clears it (GALLERY_JS); the first upload event after the click turns it into a window of 2 s, and every upload event
# within it waits for that crop and confirms it at once instead (its button, found by class), since an example is a crop
# already, and then selects the image tool as after an upload.
OPEN_CROP_JS = """
() => {
  const ed = document.querySelector('.vs-editor');
  let tries = 0;
  if (window.vsPicked === true) window.vsPicked = Date.now() + 2000;  // the photo of the picked example has arrived
  if (window.vsPicked && Date.now() <= window.vsPicked) {
    let confirmed = false;
    const confirm = () => {
      if (!ed || tries++ > 80) return;
      const ok = ed.querySelector('.crop-confirm-button button');
      if (ok) { ok.click(); confirmed = true; return setTimeout(confirm, 150); }
      if (!confirmed) return setTimeout(confirm, 100);  // the crop of the new photo is not open yet
      // the crop is confirmed: select the image tool, as after an upload (else the hidden brush stays selected)
      const tool = ed.querySelector('.toolbar-wrap .half-container:not(.right) > button');
      if (!tool) return setTimeout(confirm, 100);
      if (!tool.classList.contains('highlight')) tool.click();
    };
    return setTimeout(confirm, 100);
  }
  window.vsPicked = false;
  // the editor can select its brush once the image has loaded: repeat until the image tool and its crop are selected
  const open = () => {
    if (!ed || tries++ > 50) return;
    const tool = !ed.querySelector('.empty') && ed.querySelector('.toolbar-wrap .half-container:not(.right) > button');
    if (!tool) return setTimeout(open, 100);
    if (!tool.classList.contains('highlight')) { tool.click(); return setTimeout(open, 150); }
    const sub = ed.querySelectorAll('.toolbar-wrap .half-container.right > button');
    const crop = sub[sub.length - 1];
    if (!crop || !crop.classList.contains('highlight')) { crop?.click(); setTimeout(open, 150); }
  };
  setTimeout(open, 200);
}
"""
FIT_JS = """
() => setTimeout(() => {
  const ed = document.querySelector('.vs-editor');
  const zoom = ed && !ed.querySelector('.empty') && ed.querySelector('.zoom-number [role=button]');
  if (!zoom) return;
  zoom.click();
  setTimeout(() => ed.querySelector('.zoom-controls li:first-child button')?.click(), 50);
}, 300)
"""
# Click on [data-action] inside a custom HTML part -> Python event with {action, id}. The selected card, and on the
# Timeline tab the block and the row of the opened sighting, are highlighted at once; the scroll position of the candidate
# list survives the re-render and is reset for a new query; a sighting opened on the Timeline tab is scrolled into view.
ACTIONS_JS = """
let scroll = 0, query = null, opened = null;
element.addEventListener('click', (e) => {
  const t = e.target.closest('[data-action]');
  if (!t || t.disabled) return;
  if (t.dataset.action === 'select') {
    element.querySelectorAll('.vs-card.is-selected').forEach((c) => c.classList.remove('is-selected'));
    t.classList.add('is-selected');
  }
  if (t.dataset.action === 'example') {
    element.querySelectorAll('.vs-example.is-selected').forEach((c) => c.classList.remove('is-selected'));
    t.classList.add('is-selected');
    window.vsPicked = true;  // the next upload event of the editor is the photo of this example (OPEN_CROP_JS)
  }
  if (t.dataset.action === 'open') {
    element.querySelectorAll('.vs-timeline .is-selected').forEach((c) => c.classList.remove('is-selected'));
    element.querySelectorAll('.vs-timeline [data-sid]').forEach((c) => {
      if (c.dataset.sid === t.dataset.id) c.classList.add('is-selected');
    });
  }
  trigger('click', {action: t.dataset.action, id: t.dataset.id || null});
});
element.addEventListener('scroll', (e) => {
  if (e.target.classList && e.target.classList.contains('vs-list-scroll')) scroll = e.target.scrollTop;
}, true);
watch('value', () => {
  const d = element.querySelector('.vs-tl-detail');
  if (d && d.dataset.id !== opened) d.scrollIntoView({block: 'nearest', behavior: 'smooth'});
  opened = d ? d.dataset.id : null;
  const l = element.querySelector('.vs-list-scroll[data-query]');
  if (!l) return;
  if (l.dataset.query !== query) { query = l.dataset.query; scroll = 0; }
  l.scrollTop = scroll;
});
"""


PLAYER_JS = (HERE / "player.js").read_text()  # playback in the browser, appended to ACTIONS_JS on the Timeline tab
# the upload event of the editor sends whether it belongs to a picked example (OPEN_CROP_JS) in a hidden checkbox
PICKING_JS = "(photo, picking, s) => [photo, window.vsPicked === true || (!!window.vsPicked && Date.now() <= window.vsPicked), s]"
# appended to ACTIONS_JS on the gallery: a photo the user puts into the editor is not the picked example (OPEN_CROP_JS)
GALLERY_JS = """
if (!window.vsPickWatch) {
  window.vsPickWatch = true;
  for (const type of ['pointerdown', 'keydown', 'drop', 'paste']) {
    document.addEventListener(type, (e) => {
      if (type === 'paste' || e.target.closest?.('.vs-editor')) window.vsPicked = false;
    }, true);
  }
}
"""


def theme():
    """Gradio theme mapped onto the design tokens (the same variables in light and dark mode: tokens.css switches them)."""
    v = dict(body_background_fill="var(--vs-page)", body_text_color="var(--vs-fg)", body_text_color_subdued="var(--vs-muted)",
             background_fill_primary="var(--vs-bg)", background_fill_secondary="var(--vs-subtle)",
             border_color_primary="var(--vs-border)", border_color_accent="var(--vs-accent)",
             block_background_fill="var(--vs-bg)", block_border_color="var(--vs-border)",
             block_label_text_color="var(--vs-fg)", block_title_text_color="var(--vs-fg)", block_info_text_color="var(--vs-muted)",
             input_background_fill="var(--vs-bg)", input_border_color="var(--vs-border-strong)",
             input_border_color_focus="var(--vs-accent)", input_placeholder_color="var(--vs-fg)",
             button_primary_background_fill="var(--vs-accent)", button_primary_background_fill_hover="var(--vs-accent-hover)",
             button_primary_text_color="var(--vs-accent-fg)", button_primary_border_color="var(--vs-accent)",
             button_secondary_background_fill="var(--vs-bg)", button_secondary_background_fill_hover="var(--vs-subtle)",
             button_secondary_border_color="var(--vs-border-strong)", button_secondary_text_color="var(--vs-fg)",
             slider_color="var(--vs-accent)", color_accent="var(--vs-accent)", color_accent_soft="var(--vs-accent-subtle)",
             link_text_color="var(--vs-accent)", checkbox_label_background_fill_selected="var(--vs-accent-subtle)")
    t = gr.themes.Base(font=FONTS, font_mono=MONO)
    dark = {f"{k}_dark": x for k, x in v.items() if f"{k}_dark" in inspect.signature(t.set).parameters}
    return t.set(**v, **dark)


def css():
    icons = (f".vs-search-btn::before{{-webkit-mask-image:{css_url('search')};mask-image:{css_url('search')}}}\n"
             f".vs-dropdown .icon-wrap{{-webkit-mask-image:{css_url('chevron-down')};mask-image:{css_url('chevron-down')}}}\n"
             f".vs-editor .empty::before{{-webkit-mask-image:{css_url('upload')};mask-image:{css_url('upload')}}}\n")
    return "\n".join((HERE / f).read_text() for f in ("tokens.css", "style.css")) + icons


def editor_photo(value):
    """The photo in the query panel as an RGB PIL image (the cropped composite of the editor), or None."""
    im = value.get("composite") if isinstance(value, dict) else None
    if im is None or value.get("background") is None:
        return None
    return im.convert("RGB")


class Replaced(float):
    """A slider value that was outside the slider's range, replaced by the nearest value of the range."""


def clamp(payload, low, high):
    """Slider input -> a value in [low, high] (Replaced if it was outside), or None if it is no number (empty box)."""
    try:
        v = float(payload)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    c = min(max(v, low), high)
    return c if c == v else Replaced(c)


class Slider(gr.Slider):
    """gr.Slider that clamps its input. Gradio 6.33 rejects a value outside the range, or an empty box, with an error
    on this and every later event that reads the slider; here the value is clamped instead (None for an empty box),
    and the handlers put the applied value back into the box. A subclass, not a patched instance: Gradio rebuilds the
    component of a session from its class when an event updates it."""

    def preprocess(self, payload):
        return clamp(payload, self.minimum, self.maximum)

    def get_block_name(self):
        return "slider"  # the same component in the browser


def check_manifest(m):
    """What the screen reads from a manifest beyond what load_index() guarantees; ValueError with the reason."""
    if not m["scenarios"] or not all(isinstance(x, str) for x in m["scenarios"]):
        raise ValueError(f"the manifest lists no scenario names (scenarios: {m['scenarios']!r})")
    if not all(isinstance(c, dict) and isinstance(c.get("scenario"), str) and isinstance(c.get("camera"), str)
               for c in m["cameras"]):
        raise ValueError("every entry of the manifest's cameras needs a scenario and a camera name")
    if m["threshold"] is not None and not 0 <= m["threshold"] <= 1:
        raise ValueError(f"the manifest's threshold {m['threshold']} is outside [0, 1], the range of the matching threshold")


def time_prior_table(manifest):
    """(path, table) of the camera-pair travel-time prior that applies to every scenario of the index; ValueError with the
    reason when the index holds no linking or a scenario has no table (vehicle_search/priors)."""
    if not isinstance(manifest.get("linking"), dict):
        raise ValueError("the index holds no linking, whose method and threshold the re-linking with the prior would use")
    found = {sc: range_prior.table_for(sc) for sc in manifest["scenarios"]}
    missing = [sc for sc, f in found.items() if f is None]
    if missing:
        have = sorted({sc for _, t in range_prior.tables() for sc in t.get("apply_to", [])})
        raise ValueError(f"no camera-pair travel-time prior table applies to scenario {', '.join(missing)} (tables exist for "
                         f"{', '.join(have) or 'no scenario'}); start the demo with --time-prior off")
    if len({p for p, _ in found.values()}) > 1:
        raise ValueError("the scenarios of the index have different prior tables; use an index of one scenario")
    return next(iter(found.values()))


def gate_label(gate):
    """Short name of a stored time gate for the log: its name, with the seconds of max_gap."""
    return f"max_gap {gate['params']['seconds']:g} s" if gate["name"] == "max_gap" else gate["name"]


def apply_time_prior(index, choice):
    """--time-prior. "off": the index stays as loaded, and the suggestions use its stored linking. "range": the index is
    re-linked in memory with the method, threshold and group score of its stored linking and the time gate `range` of the
    prior table (time_prior_table) in place of the stored gate; index.groups and the manifest's linking entry are replaced
    in memory, nothing is written to the index directory. -> None ("off") or what was done (for the log); ValueError as
    time_prior_table."""
    if choice == "off":
        return None
    path, table = time_prior_table(index.manifest)
    entry, gate = index.manifest["linking"], link.RangeGate(table)
    method, threshold, k = entry["method"], entry["params"]["threshold"], entry["params"].get("k")
    t0 = time.perf_counter()
    groups = link.link(index, method, threshold, k, gate)
    seconds = time.perf_counter() - t0
    n = int(groups.max()) + 1 if len(groups) else 0
    index.groups = groups
    index.manifest = dict(index.manifest, linking=link.linking_entry(method, threshold, k, gate, entry["group_score"], n))
    return dict(table=os.path.basename(path), learned_from=table.get("learned_from"), method=method, threshold=threshold,
                groups=n, stored_gate=entry["gate"], stored_groups=entry["groups"], seconds=seconds)


def load_examples(manifest, directory=EXAMPLES):
    """The example photos of the Search tab (directory/examples.json) as [dict(id, scenario, camera, path)], in the
    order of the file; [] when the directory has none, the file cannot be read, or the index does not hold the scenario
    and camera of every example (the examples are cut from the S05 videos and are offered with an index of S05 only)."""
    try:
        with open(os.path.join(directory, "examples.json")) as f:
            items = json.load(f)["examples"]
        out = [dict(id=Path(e["file"]).stem, scenario=e["scenario"], camera=e["camera"],
                    path=os.path.join(os.path.abspath(directory), e["file"])) for e in items]
        have = {(c["scenario"], c["camera"]) for c in manifest["cameras"]}
        if not out or any((e["scenario"], e["camera"]) not in have or not os.path.isfile(e["path"]) for e in out):
            return []
    except (OSError, ValueError, KeyError, TypeError):  # no file, or one that is not what select_examples.py writes
        return []
    return out


def is_example(photo, example):
    """True if the background of an editor value is the photo of the example (dict of load_examples): the same size and
    the same pixels within 1 level on average (the browser may decode the JPEG slightly differently)."""
    bg = photo.get("background") if isinstance(photo, dict) else None
    if bg is None or example is None:
        return False
    with Image.open(example["path"]) as im:
        if bg.size != im.size:
            return False
        a, b = np.asarray(bg.convert("RGB"), np.int16), np.asarray(im.convert("RGB"), np.int16)
    return float(np.abs(a - b).mean()) <= 1.0


def cameras_of(manifest, scenario):
    """Choices of the camera filter for a scenario ("" or None: all scenarios)."""
    return [ss.ALL_CAMERAS, *sorted({c["camera"] for c in manifest["cameras"] if scenario in (None, "", c["scenario"])})]


def video_maker(index, directory=None):
    """The playback.Maker of the clips of an index. directory: where the clips and videos are kept (None: a temporary
    directory of this run, removed at exit, so that they are kept only while the server runs)."""
    if directory is None:
        directory = tempfile.mkdtemp(prefix="vehicle-search-video-")
        atexit.register(shutil.rmtree, directory, True)
    m = playback.Maker(directory, playback.index_identity(index.path), VIDEO, VIDEO_WORKERS)
    atexit.register(m.close)  # registered after the removal of the directory, so it runs before it
    return m


def build(searcher, dataset_root=None, maker=None, examples_dir=EXAMPLES):
    """The Gradio app over one Searcher. dataset_root: CityFlowV2 root for the supporting frames and the footage (None:
    the default). maker: the playback.Maker of the footage (None: video_maker(), in a temporary directory).
    examples_dir: the example photos (load_examples), offered when the index holds their scenario and cameras."""
    index, manifest = searcher.index, searcher.index.manifest
    check_manifest(manifest)
    t0 = float(manifest["threshold"]) if manifest["threshold"] is not None else 0.0
    maker = maker or video_maker(index)
    examples = load_examples(manifest, examples_dir)
    example_of = {e["id"]: e for e in examples}
    gr.set_static_paths([os.path.join(os.path.abspath(index.path), "thumbs"), os.path.abspath(maker.dir),
                         *([os.path.abspath(examples_dir)] if examples else [])])
    scen = [(render.scenario_label(manifest, x), x) for x in manifest["scenarios"]]
    scen = scen if len(scen) == 1 else [(f"All scenarios · {len(manifest['cameras'])} cameras", ""), *scen]
    initial = ss.Options(scenario=scen[0][1] or None, top_k=TOP_K, threshold=t0)

    def thumb_url(path):
        return "/gradio_api/file=" + quote(path)

    def decode(h):
        """Supporting frames of a sighting (0.1 to 0.5 s on the CPU): the first, middle and last of its embedding frames
        (the frames with its largest boxes), preferring untruncated boxes; or the reason why they are not available."""
        cam = next(c for c in manifest["cameras"] if (c["scenario"], c["camera"]) == (h.scenario, h.camera))
        boxes = {int(r[0]): tuple(r[1:5]) for r in index.boxes(h.row)}
        picks = render.frame_choice(index.sightings[h.row]["embedding_frames"], boxes, cam["width"], cam["height"]) or None
        try:
            fr = []
            for f in sighting_frames(index, h.row, FRAMES, dataset_root, box_color=None, frames=picks):
                im, box = render.frame_view(f.image, f.box, FRAME_SIDE)
                fr.append(dict(frame=f.frame, time=f.time, src=render.jpeg_uri(im, FRAME_SIDE), box=box))
        except (OSError, ValueError, RuntimeError) as e:
            fr = f"{e} (option --dataset of the demo)" if isinstance(e, FileNotFoundError) else str(e)
        return fr

    def cached(h, mine, other):
        """(sighting id, frames) of h from one of the two caches of the session, or decoded: once per selection."""
        return next((c for c in (mine, other) if c is not None and c[0] == h.sighting_id), None) or (h.sighting_id, decode(h))

    def frames_of(s):
        """Supporting frames of the sighting selected on the Search tab."""
        h = ss.selected_hit(s)
        if h is None:
            return None
        s.frames = cached(h, s.frames, s.opened_frames)
        return s.frames[1]

    def opened_frames_of(s):
        """Supporting frames of the sighting opened on the Timeline tab."""
        r = ss.opened_row(s)
        if r is None:
            return None
        s.opened_frames = cached(r.hit, s.opened_frames, s.frames)
        return s.opened_frames[1]

    row_of = {x["sighting_id"]: i for i, x in enumerate(index.sightings)}
    clip_cache = {}

    def clips(ids):
        """playback.Clip of each sighting id (built once per sighting)."""
        for sid in ids:
            if sid not in clip_cache:
                clip_cache[sid] = playback.clip_of(index, row_of[sid], dataset_root)
        return [clip_cache[sid] for sid in ids]

    def video_of(path, cl):
        """What the session keeps of a prepared video: its URL, its key and the clip table for player.js."""
        return dict(url=thumb_url(path), key=Path(path).stem, clips=playback.clip_table(cl))

    def progress_of(s):
        """(status, frames done, frames) of each sighting of the video being prepared, or None."""
        pb = s.playback
        if pb is None or pb.video is not None:
            return None
        return [(*maker.state(c), c.frames) for c in clips(pb.ids)]

    def kept(s):
        """A video asked for that is kept already (the timeline was played before) is shown at once."""
        pb = s.playback
        if pb is not None and pb.video is None and pb.error is None:
            cl = clips(pb.ids)
            path = maker.joined(cl)
            if path is not None:
                ss.prepared(s, pb.token, video_of(path, cl))

    def kept_frames(s):
        """Supporting frames of the opened sighting if one of the session's caches holds them, else None: neither decodes
        nor writes the session (for on_prepare, outside the session's queue)."""
        r = ss.opened_row(s)
        c = next((c for c in (s.opened_frames, s.frames) if r is not None and c is not None and c[0] == r.hit.sighting_id),
                 None)
        return c[1] if c is not None else None

    def timeline_of(s, read_only=False):
        """The Timeline tab; read_only: from what the session holds (the frames of an opened sighting only if cached)."""
        return render.timeline(s, kept_frames(s) if read_only else opened_frames_of(s), thumb_url, progress_of(s))

    held, running, claim = {}, set(), threading.Lock()  # id(session) -> (Playback, jobs); (session, token) prepared

    def hold(s, renew=False):
        """The clips of the video a session asks for are made from the moment it asks (Play timeline, a change of the
        rows), and let go when it no longer asks (video shown or failed, stopped, rows changed): Maker.release cancels
        the clips nobody waits for that have not started. renew: ask again for the clips that are not kept (one whose
        job another session replaced and then let go). The playback is read under the lock, so that a call that comes
        late cannot put back the clips of an earlier preparation."""
        with claim:
            pb = s.playback
            want = pb if pb is not None and pb.video is None and pb.error is None else None
            cur = held.get(id(s))
            if (cur[0] if cur else None) is want and not renew:
                return
            if want is not None:
                held[id(s)] = (want, maker.request(clips(want.ids)))  # before the release: shared clips keep a waiter
            elif cur is not None:
                del held[id(s)]
        if cur is not None:
            maker.release(cur[1])

    def let_go(s):
        """The page of a session went away during a preparation: its clips are no longer waited for."""
        with claim:
            cur = held.pop(id(s), None)
        if cur is not None:
            maker.release(cur[1])

    def show(s):
        kept(s)
        hold(s)
        return render.results(s, frames_of(s), thumb_url, bool(examples)), timeline_of(s), s

    def camera_of(s):
        """The camera of the example photo in the query panel, or None."""
        e = example_of.get(s.example)
        return e["camera"] if e is not None else None

    def panel(s, size):
        """The line under the query photo (size: of the photo in the panel, or None), its help text and the gallery."""
        return (render.photo_caption(size, camera_of(s)), render.photo_help(camera_of(s)),
                render.example_gallery(examples, s.example, thumb_url))

    def on_prepare(s):
        """Show the progress of the video asked for by the session (Play timeline, or its rows changed during playback)
        and join its clips when all are kept. Runs outside the session's queue, so that neither the session's other
        events nor other users' searches wait for the encoding; the clips are made by the shared workers of the maker
        (hold(), from the event that asked for the video). It ends when the video is shown, when it cannot be made, or
        when it is no longer asked for (stopped, or the rows changed again: a newer preparation takes over and reuses
        the clips); in that case it shows the tab once more as it is then, so that a render of its own that arrives
        after the stop is replaced. The session is only read here, apart from its playback (ss.prepared, ss.failed):
        the supporting frames of an opened sighting are shown only when they are cached."""
        pb = s.playback
        mine = (id(s), pb.token) if pb is not None else None
        with claim:
            if pb is None or pb.video is not None or pb.error is not None or mine in running:
                mine = None
            else:
                running.add(mine)
        if mine is None:
            yield gr.skip()
            return
        token, cl, shown, closed = pb.token, clips(pb.ids), None, False

        def current():  # the playback is read once per look: Stop (in the session's queue) can end it at any moment
            p = s.playback
            return p if p is not None and p.token == token else None

        try:
            while True:
                if current() is None:  # stopped, or the rows changed: a newer preparation takes over
                    if shown is not None:  # the session as it is now, after an earlier render that may arrive late
                        yield timeline_of(s, read_only=True)
                    break
                hold(s)
                states = [maker.state(c) for c in cl]
                if any(st == "none" for st, _ in states):
                    hold(s, renew=True)
                bad = next(((c, maker.error(c)) for c, (st, _) in zip(cl, states) if st == "failed"), None)
                if bad is not None:
                    ss.failed(s, token, f"Camera {bad[0].camera}: {bad[1] or 'the clip could not be made'}")
                elif all(st == "ready" for st, _ in states):
                    try:
                        ss.prepared(s, token, video_of(maker.video(cl), cl))
                    except (OSError, RuntimeError, ValueError) as e:
                        ss.failed(s, token, str(e))
                pb = current()
                done = pb is None or pb.video is not None or pb.error is not None
                if done or states != shown:
                    shown = states
                    yield timeline_of(s, read_only=True)
                if done:
                    break
                time.sleep(POLL)
            if shown is None:
                yield gr.skip()
        except GeneratorExit:  # Gradio closed the event: the page went away
            closed = True
            raise
        finally:
            if closed:
                let_go(s)
            else:
                hold(s)  # let go of the clips unless they are still asked for
            with claim:
                running.discard(mine)

    def read(scenario, cameras, top_k, threshold, s):
        """Options from the widgets -> (Options, updates of the two slider boxes). An empty slider box keeps the applied
        value; an empty or replaced value is put back into its box."""
        k = s.options.top_k if top_k is None else int(top_k)
        t = s.options.threshold if threshold is None else float(threshold)
        boxes = [gr.update(value=x) if raw is None or isinstance(raw, Replaced) else gr.skip()
                 for raw, x in ((top_k, k), (threshold, t))]
        cams = tuple(c for c in cameras or () if c != ss.ALL_CAMERAS)
        return ss.Options(scenario=scenario or None, cameras=cams, top_k=k, threshold=t), boxes

    def apply(s, step):
        """Run a transition of the session; a ValueError (filters the index does not have) leaves it unchanged."""
        try:
            step()
        except ValueError as e:
            gr.Warning(f"Not applied: {e}")
        return show(s)

    def on_search(photo, clears, s):
        """Search with the options the session holds (each option change sets them), not with the widget values of the
        click: the request of a search arrives after the editor has sent its image, so an option change made just
        after the click is often applied first. For the same reason a search clicked before a Clear is dropped when the
        Clear was applied first (`clears` is the number of clears the page had seen at the click)."""
        if clears is not None and int(clears) != s.clears:
            return gr.skip(), gr.skip(), s
        img = editor_photo(photo)
        if img is None:
            gr.Warning("Upload a photo of the vehicle first.")
            return gr.skip(), gr.skip(), s
        v, photo_uri, thumb = searcher.embed(img), render.jpeg_uri(img, PHOTO_SIDE), render.jpeg_uri(img, THUMB_SIDE)
        return apply(s, lambda: ss.search(s, index, v, photo_uri, s.options, thumb, camera_of(s)))

    failed_picks = itertools.count(1)

    def on_example(s, evt: gr.EventData):
        """An example picked: it is selected and searched at once with the options the session holds, as a new query
        (no crop step: it is a crop already) -> (caption, help, gallery, results, timeline, state, clears). The photo is
        embedded as it is stored, not as the editor sends it back, and is put into the editor by on_example_photo."""
        e = example_of.get((evt._data or {}).get("id"))
        if e is None:
            return (gr.skip(),) * 6 + (s.clears,)
        with Image.open(e["path"]) as im:
            img = im.convert("RGB")
        v, photo_uri, thumb = searcher.embed(img), render.jpeg_uri(img, PHOTO_SIDE), render.jpeg_uri(img, THUMB_SIDE)
        try:
            ss.pick(s, index, e["id"], e["camera"], v, photo_uri, s.options, thumb)
        except ValueError as err:  # options the index does not have: nothing changes
            gr.Warning(f"Not applied: {err}")
            # the gallery again, with a mark that differs from the last, so that the page replaces the tile it marked
            gallery = render.example_gallery(examples, s.example, thumb_url) + f"<!-- {next(failed_picks)} -->"
            return gr.skip(), gr.skip(), gallery, *show(s), s.clears
        return *panel(s, img.size), *show(s), s.clears

    def on_example_photo(s):
        """After a pick, its photo goes into the editor if the example is still selected: in the session's queue, an
        upload, a removal or a Clear made while the example was searched came first and keeps its photo."""
        e = example_of.get(s.example)
        if e is None:
            return gr.skip()
        s.holds_photo = True
        return e["path"]

    def on_options(scenario, cameras, top_k, threshold, s):
        o, boxes = read(scenario, cameras, top_k, threshold, s)
        return *apply(s, lambda: ss.set_options(s, index, o)), *boxes

    def on_scenario(scenario, top_k, threshold, s):
        return (gr.update(choices=cameras_of(manifest, scenario), value=[ss.ALL_CAMERAS]),
                *on_options(scenario, [], top_k, threshold, s))

    def on_cameras(scenario, cameras, top_k, threshold, s):
        shown, cams = ss.camera_choice(cameras, s.options.cameras)
        if cams == s.options.cameras and shown == list(cameras or []):  # nothing changed, e.g. the echo of an update
            return (gr.skip(),) * 6
        return shown, *on_options(scenario, cams, top_k, threshold, s)

    def on_action(s, evt: gr.EventData):
        """A click in the results or on the Timeline tab -> (results, timeline, state, selected tab). Confirm and reject
        (Remove on the Timeline tab) act on the latest query from either tab."""
        d = evt._data or {}
        a, sid, tab = d.get("action"), d.get("id"), gr.skip()
        if a == "select":
            ss.select(s, sid)
        elif a == "confirm":
            ss.confirm(s, sid)
        elif a == "confirm-all":
            ss.confirm_all(s)
        elif a == "reject":
            return *apply(s, lambda: ss.reject(s, index, sid)), tab
        elif a == "use" and str(sid).isdigit():
            ss.use(s, int(sid))
        elif a == "change":
            ss.change(s)
        elif a == "back":
            ss.back(s)
        elif a == "open":
            ss.open_sighting(s, sid)
        elif a == "close":
            ss.close(s)
        elif a == "play":
            ss.play(s)
        elif a == "stop":
            ss.stop(s)
        elif a in ("goto-search", "add"):
            tab = gr.update(selected="search")
        return *show(s), tab

    def on_clear(s):
        return EMPTY_EDITOR, *panel(ss.clear(s), None), *show(s), s.clears

    def on_photo(photo, s):
        """The photo in the panel changed (an upload, a crop, a picked example, a removal) -> (caption, help, gallery);
        without a photo no example is selected. After the server sets a photo or empties the editor, the editor can also
        send changes with the photo it held before: a change with a photo while the panel holds none (after Clear or a
        removal) is ignored, and an upload, whose change can come before or after it, shows its photo itself (on_upload).
        A crop keeps the selection, since the size of a photo in such a late change cannot tell a crop apart."""
        img = editor_photo(photo)
        if img is None:
            ss.drop_example(s).holds_photo = False
        elif not s.holds_photo:
            return gr.skip(), gr.skip(), gr.skip()
        return panel(s, img.size if img is not None else None)

    def on_upload(photo, picking, s):
        """A photo uploaded (or pasted) by the user replaces a picked example. The editor fires this event also when the
        server puts the photo of a picked example into it, twice when it held a photo before, the first time with that
        earlier photo: such an event (marked by the page, `picking`, or carrying the example's own file) changes nothing;
        the editor's change events show the photo."""
        if picking or is_example(photo, example_of.get(s.example)):
            return gr.skip(), gr.skip(), gr.skip()
        ss.drop_example(s).holds_photo = True
        return on_photo(photo, s)

    def on_remove(s):
        """The button under the photo removes it (and the selection of an example); the results stay."""
        ss.drop_example(s).holds_photo = False
        return EMPTY_EDITOR, *panel(s, None)

    with gr.Blocks(title="Vehicle Search", fill_width=True, analytics_enabled=False) as app:
        state = gr.State(ss.Session(options=initial))
        gr.HTML(render.header(manifest), elem_classes="vs-header-block")
        with gr.Tabs(elem_classes="vs-tabs") as tabs:
            with gr.Tab("Search", id="search"), gr.Row(elem_classes="vs-main", equal_height=False):
                with gr.Column(elem_classes="vs-side", scale=0, min_width=320):
                    with gr.Column(elem_classes="vs-panel vs-photo-panel"):
                        gr.HTML(render.panel_title("Query photo"))
                        photo = gr.ImageEditor(
                            type="pil", image_mode="RGB", sources=["upload", "clipboard"], transforms=["crop"], layers=False,
                            # Gradio 6.33 shows the editor's toolbar (and with it the crop tool) only when brush and
                            # eraser exist; the brush paints fully transparent 1 px strokes and style.css hides its buttons.
                            brush=gr.Brush(default_size=1, colors=[("#000000", 0.0)], color_mode="fixed"),
                            placeholder="Drop a photo here or click to upload", show_label=False, container=False,
                            height=200, elem_classes="vs-editor")
                        caption = gr.HTML(render.photo_caption(None), js_on_load=ACTIONS_JS)
                        help_ = gr.HTML(render.photo_help())
                        gallery = gr.HTML(render.example_gallery(examples, None, thumb_url), js_on_load=ACTIONS_JS + GALLERY_JS,
                                          visible=bool(examples), elem_id="vs-examples")
                    with gr.Column(elem_classes="vs-panel vs-options"):
                        gr.HTML(render.panel_title("Search options"))
                        scenario = gr.Dropdown(scen, value=scen[0][1], label="Scenario", filterable=False, elem_classes="vs-dropdown")
                        cameras = gr.Dropdown(cameras_of(manifest, scen[0][1]), value=[ss.ALL_CAMERAS], multiselect=True,
                                              label="Cameras", filterable=False, elem_classes="vs-dropdown vs-cameras")
                        top_k = Slider(1, TOP_K_MAX, value=TOP_K, step=1, label="Number of results", elem_classes="vs-slider")
                        gr.HTML(render.help_text("Candidates shown, ranked by similarity."))
                        threshold = Slider(0, 1, value=t0, step=0.01, label="Matching threshold", elem_classes="vs-slider")
                        gr.HTML(render.help_text(render.threshold_help(manifest["threshold"])))
                    with gr.Row(elem_classes="vs-buttons"):
                        search_btn = gr.Button("Search", variant="primary", elem_classes="vs-search-btn")
                        clear_btn = gr.Button("Clear", variant="secondary", elem_classes="vs-clear-btn")
                with gr.Column(elem_classes="vs-results-col", scale=1):
                    results = gr.HTML(render.empty_state(bool(examples)), js_on_load=ACTIONS_JS, elem_id="vs-results")
                    # number of clears and picked examples, sent with each search
                    clears = gr.Number(0, precision=0, visible="hidden")
                    picking = gr.Checkbox(False, visible="hidden")  # an upload event of the editor is a pick's (PICKING_JS)
            with gr.Tab("Timeline", id="timeline"):
                timeline = gr.HTML(render.timeline(ss.Session(), None, thumb_url), js_on_load=ACTIONS_JS + PLAYER_JS,
                                   elem_id="vs-timeline")

        opts, out, boxes = [scenario, cameras, top_k, threshold, state], [results, timeline, state], [top_k, threshold]
        under = [caption, help_, gallery]  # the line under the photo, its help text and the example photos
        quiet = dict(show_progress="hidden", trigger_mode="always_last")  # option changes: only the last one counts
        # the video of a timeline is prepared after the event that asked for it, outside the session's queue (on_prepare)
        prepare = dict(fn=on_prepare, inputs=state, outputs=timeline, show_progress="hidden", concurrency_id="video",
                       concurrency_limit=None)
        search_btn.click(on_search, [photo, clears, state], out, show_progress="minimal", **STATE)
        clear_btn.click(on_clear, state, [photo, *under, *out, clears], show_progress="hidden", **STATE).then(**prepare)
        gallery.click(on_example, state, [*under, *out, clears], show_progress="minimal", trigger_mode="multiple",
                      **STATE).then(on_example_photo, state, photo, show_progress="hidden", **STATE)
        # every click in the results and on the Timeline tab is applied, in order, even when made while the previous one runs
        for part in (results, timeline):
            part.click(on_action, state, [*out, tabs], show_progress="hidden", trigger_mode="multiple", **STATE).then(**prepare)
        caption.click(on_remove, state, [photo, *under], show_progress="hidden", **STATE)
        # the panel reads the session (the picked example), so these run in its queue: an upload after a pick is
        # applied after it, whichever of upload and change arrives first. Every change is sent when it happens
        # ("multiple"): with "always_last" the page would hold one back while the previous one waits in the queue and
        # send it after a Clear clicked meanwhile, which would show the caption of the removed photo again
        photo.change(on_photo, [photo, state], under, show_progress="hidden", trigger_mode="multiple", **STATE)
        photo.upload(on_upload, [photo, picking, state], under, js=PICKING_JS, show_progress="hidden", **STATE)
        photo.upload(None, None, None, js=OPEN_CROP_JS)
        photo.change(None, None, None, js=FIT_JS)
        scenario.input(on_scenario, [scenario, top_k, threshold, state], [cameras, *out, *boxes], **quiet, **STATE)
        # change, not input: a camera removed with Backspace fires only change; on_cameras ignores unchanged values
        cameras.change(on_cameras, opts, [cameras, *out, *boxes], **quiet, **STATE)
        for slider in (top_k, threshold):
            slider.change(on_options, opts, [*out, *boxes], **quiet, **STATE)
    return app


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--index", required=True, help="index directory built by vehicle_search.build_index")
    ap.add_argument("--checkpoint", default=None, help="checkpoint of the fine-tuned embedder (indexes built with `finetuned`)")
    ap.add_argument("--dataset", default=None, help="CityFlowV2 root (AICity22_Track1_MTMC_Tracking) for the supporting "
                                                     "frames (default: the repository's dataset/)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="device of the embedder (default auto)")
    ap.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860, help="port (default 7860)")
    ap.add_argument("--time-prior", choices=TIME_PRIORS, default="off",
                    help="suggested timelines: the index's stored linking (off, default), or a re-linking at start with the "
                         "camera-pair travel-time prior in place of its time gate (range)")
    args = ap.parse_args(argv)
    if not os.path.isfile(os.path.join(args.index, "manifest.json")):
        ap.error(f"--index: no index at {args.index} (manifest.json not found)")
    if args.checkpoint is not None and not os.path.isfile(args.checkpoint):
        ap.error(f"--checkpoint: file not found: {args.checkpoint}")
    if args.dataset is not None and not os.path.isdir(args.dataset):
        ap.error(f"--dataset: directory not found: {args.dataset}")
    return ap, args


def load_searcher(ap, args):
    """Searcher of the index, with errors that name the option to fix."""
    try:
        manifest = load_index(args.index).manifest
        check_manifest(manifest)
    except ValueError as e:  # IndexFormatError, or a manifest the screen cannot show
        ap.error(f"--index: unusable index at {args.index}: {e}")
    if args.time_prior != "off":
        try:
            time_prior_table(manifest)  # before the model is loaded
        except ValueError as e:
            ap.error(f"--time-prior {args.time_prior}: {e}")
    embedder = manifest["models"]["embedder"]
    if embedder.get("name") == "finetuned" and args.checkpoint is None:
        ap.error(f"--checkpoint: the index was built with the fine-tuned embedder (checkpoint {embedder.get('checkpoint')}, "
                 f"SHA-256 {str(embedder.get('checkpoint_sha256', '?'))[:12]}...); pass that file")
    if embedder.get("name") != "finetuned" and args.checkpoint is not None:
        print(f"note: --checkpoint is ignored, the index was built with {embedder.get('name')}", file=sys.stderr)
    try:
        return Searcher(args.index, args.checkpoint, args.device)
    except Exception as e:  # a checkpoint of another model or no checkpoint at all, a bad device
        ap.error(f"cannot load the embedder of the index: {type(e).__name__}: {e}")


def _interrupt(signum, frame):
    raise KeyboardInterrupt  # Gradio then closes the server as on Ctrl+C, and the temporary directory is removed


def main(argv=None):
    ap, args = parse_args(argv)
    searcher = load_searcher(ap, args)
    try:
        done = apply_time_prior(searcher.index, args.time_prior)
    except ValueError as e:
        ap.error(f"--time-prior {args.time_prior}: {e}")
    if done is not None:
        print(f"time prior: re-linked {len(searcher.index):,} sightings with {done['method']} at {done['threshold']} and the "
              f"camera-pair travel-time prior ({done['table']}, learned from {done['learned_from']}) into {done['groups']:,} "
              f"groups in {done['seconds']:.2f} s (stored linking: gate {gate_label(done['stored_gate'])}, "
              f"{done['stored_groups']:,} groups)", file=sys.stderr)
    if args.dataset is None and not os.path.isdir(config.project_path(config.DEFAULTS["paths"]["dataset"])):
        print("note: the dataset is not at its default place; supporting frames need --dataset", file=sys.stderr)
    maker = video_maker(searcher.index)
    app = build(searcher, args.dataset, maker)
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        app.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=False,
                                                     theme=theme(), css=css(), footer_links=[], show_error=True)
    finally:
        maker.close()  # stop the encoding before the clips are removed


if __name__ == "__main__":
    main()
