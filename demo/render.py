"""HTML of the custom-rendered parts of the screen and the formatting of times and scores: pure functions of the session
state, testable without Gradio and without a model. Styles are in style.css (classes vs-*), colours in tokens.css.

  header(manifest)                                   name, tagline and the facts of the index
  results(s, frames, thumb_url, examples)            the right side of the Search tab in its three states
  timeline(s, frames, thumb_url, progress)           the Timeline tab: suggested timelines (state A) or the timeline (B),
                                                     with the player while the timeline is played
  photo_caption(size, example), photo_help(example)  the line under the query photo and its help text
  example_gallery(examples, selected, url)           the example photos under the query photo
  fmt_time(seconds)                                  synchronized time as hh:mm:ss.s
"""
import base64
import html
import io
import json
import math

import numpy as np
from PIL import Image

import session as ss
from icons import svg

VISIBLE_CARDS = 6  # candidate cards that fit the list without scrolling (style.css: .vs-list-scroll)
MODEL_LABELS = {"siglip2_b_256": "SigLIP2-B 256", "siglip2_b_384": "SigLIP2-B 384"}
STEPS = ("Upload one photo of the vehicle", "Review the ranked candidate sightings",
         "Confirm matches, or pick a suggested timeline")
EXAMPLE_STEP = "Upload a photo of the vehicle, or pick an example"  # the first step when example photos are offered
PHOTO_HELP = "Crop the photo closely to one vehicle."
TRY = ("Lower the matching threshold in Search options to list weaker candidates.",
       "Use a photo that shows the side or the rear of the vehicle clearly.",
       "Check that the selected scenario and cameras cover the place and time of interest.")
esc = html.escape


# ---- formatting ----

def fmt_time(seconds):
    """Synchronized time in seconds -> "hh:mm:ss.s" (rounded to a tenth of a second)."""
    t = round(float(seconds) * 10)
    return f"{t // 36000:02d}:{t // 600 % 60:02d}:{t % 600 / 10:04.1f}"


def fmt_range(start, end):
    return f"{fmt_time(start)} – {fmt_time(end)}"


def fmt_duration(start, end):
    return f"{end - start:.1f} s"


def fmt_score(x):
    return f"{x:.2f}"


def pct(x):
    """Share of a bar for a similarity or threshold, clipped to [0, 100] %."""
    return f"{min(max(float(x), 0.0), 1.0) * 100:.1f}%"


def model_label(manifest):
    """Short name of the Re-ID model of an index, e.g. "SigLIP2-B 384, fine-tuned"."""
    e = manifest["models"]["embedder"]
    name = e.get("name", "unknown model")
    if name == "finetuned":
        return f"{MODEL_LABELS.get(e.get('base'), e.get('base', 'unknown base'))}, fine-tuned"
    return MODEL_LABELS.get(name, name)


def scenario_label(manifest, scenario):
    n = sum(c["scenario"] == scenario for c in manifest["cameras"])
    return f"{scenario} · {n} camera{'s' * (n != 1)}"


BORDER = 2  # px: a box this close to the image border is truncated (as in experiments/crop_selection)


def truncated(box, width, height):
    """True if a box (x, y, w, h) touches the border of a width x height image (within BORDER px)."""
    x, y, w, h = box
    return x <= BORDER or y <= BORDER or x + w >= width - BORDER or y + h >= height - BORDER


def frame_choice(embedding_frames, boxes, width, height):
    """Frames shown for a sighting: the first, middle and last (in time order) of its embedding frames, the frames with
    its largest boxes, among those whose box does not touch the image border; all embedding frames if fewer than three
    are left. boxes: frame -> (x, y, w, h); width, height: frame size."""
    f = sorted(embedding_frames)
    whole = [x for x in f if not truncated(boxes[x], width, height)]
    f = whole if len(whole) >= 3 else f
    return sorted({f[0], f[len(f) // 2], f[-1]}) if f else []


def frame_window(box, width, height, scale=3.0, min_width=480):
    """16:9 window (x0, y0, w, h) of a frame around a box (x, y, w, h): `scale` times the box, at least `min_width` px
    wide, as large as the frame at most, shifted to lie inside the frame."""
    x, y, w, h = box
    ww = min(width, height * 16 / 9, max(min_width, scale * max(w, h * 16 / 9)))
    wh = ww * 9 / 16
    x0 = min(max(x + w / 2 - ww / 2, 0), width - ww)
    y0 = min(max(y + h / 2 - wh / 2, 0), height - wh)
    return x0, y0, ww, wh


def frame_view(image, box, out_width=640):
    """The window of a full frame (RGB array) around the sighting's box -> (PIL image, box in % of the window as
    (left, top, width, height)), so the box can be drawn over the image in CSS."""
    x0, y0, ww, wh = frame_window(box, image.shape[1], image.shape[0])
    im = Image.fromarray(np.asarray(image)).crop((round(x0), round(y0), round(x0 + ww), round(y0 + wh)))
    im = im.resize((out_width, round(out_width * 9 / 16)), Image.Resampling.LANCZOS)
    x, y, w, h = box
    return im, (100 * (x - x0) / ww, 100 * (y - y0) / wh, 100 * w / ww, 100 * h / wh)


def jpeg_uri(image, max_side=640, quality=85):
    """data: URI of a PIL image or an RGB uint8 array as JPEG, downscaled to at most `max_side` px."""
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---- header, query panel ----

TIME_PRIOR_FACT = "Suggestions: camera-pair travel-time prior"  # header fact of a linking with the time gate `range`


def header(manifest):
    n, k = len(manifest["cameras"]), manifest["counts"]["sightings"]
    facts = [", ".join(manifest["scenarios"]), f"{n} camera{'s' * (n != 1)}", f"{k:,} sighting{'s' * (k != 1)}",
             f"Re-ID: {model_label(manifest)}"]
    linking = manifest.get("linking")
    if isinstance(linking, dict) and isinstance(linking.get("gate"), dict) and linking["gate"].get("name") == "range":
        facts.append(TIME_PRIOR_FACT)
    chips = "".join(f'<span class="vs-chip">{esc(f)}</span>' for f in facts)
    return ('<header class="vs-header"><div><h1 class="vs-page-title">Vehicle Search</h1>'
            '<p class="vs-tagline">Find a vehicle across cameras from a single photo · CityFlowV2</p></div>'
            f'<div class="vs-facts-row" aria-label="Loaded index"><span class="vs-facts-label">Index</span>{chips}</div></header>')


def panel_title(text):
    return f'<h2 class="vs-panel-title">{esc(text)}</h2>'


def help_text(text):
    return f'<p class="vs-help">{esc(text)}</p>'


def photo_caption(size, example=None):
    """Line under the query photo: its name ("Example · camera c023" for a picked example), its size in pixels (after
    cropping) and a button that removes it; empty without a photo. example: the camera of the picked example, or None."""
    if size is None:
        return '<div class="vs-photo-caption is-empty"></div>'
    name = f"Example · camera {example}" if example else "Photo to search"
    return (f'<div class="vs-photo-caption"><span>{esc(name)}</span><span class="vs-muted">{size[0]} × {size[1]}</span>'
            f'<button type="button" class="vs-icon-btn" data-action="remove" aria-label="Remove the photo">{svg("x", 16)}</button></div>')


def photo_help(example=None):
    """Help text under the query photo: ask for a close crop, or, for a picked example (its camera), say where it comes
    from and what to expect."""
    if example:
        return help_text(f"A crop from camera {example} of the indexed videos, so its own sighting in {example} ranks first.")
    return help_text(PHOTO_HELP)


def example_gallery(examples, selected=None, url=lambda p: p):
    """The example photos under the query photo: a title, a hint and a tile per example (thumbnail and camera), the
    picked one marked; "" without examples (the index does not hold their scenario and cameras). examples: [dict(id,
    scenario, camera, path)]; selected: the id of the picked example; url: file path -> URL served by the app."""
    if not examples:
        return ""
    tiles = "".join(
        f'<button type="button" class="vs-example{" is-selected" * (e["id"] == selected)}" data-action="example" '
        f'data-id="{esc(e["id"])}" aria-pressed="{str(e["id"] == selected).lower()}" title="Search with this example">'
        f'<img src="{esc(url(e["path"]))}" alt="Example from camera {esc(e["camera"])}"><span>{esc(e["camera"])}</span></button>'
        for e in examples)
    scen = join_and(sorted({e["scenario"] for e in examples}))
    return ('<section class="vs-examples" aria-label="Example photos"><h3 class="vs-examples-title">Or try an example</h3>'
            f'<p class="vs-examples-hint">Vehicles cut from the {esc(scen)} videos. Pick one to search with it.</p>'
            f'<div class="vs-example-grid">{tiles}</div></section>')


def threshold_help(manifest_threshold):
    base = "Sightings below this similarity are not reported."
    if manifest_threshold is None:
        return f"{base} No default is set for this index; 0 is no cut."
    return f"{base} The default is set on validation data."


# ---- results: empty state ----

def empty_state(examples=False):
    """The results area before a search; examples: example photos are offered under the query photo."""
    steps = "".join(f'<li><span class="vs-step">{i}</span>{esc(t)}</li>'
                    for i, t in enumerate((EXAMPLE_STEP, *STEPS[1:]) if examples else STEPS, 1))
    title = "Upload a photo or pick an example" if examples else "Upload a photo to start"
    return (f'<section class="vs-panel vs-empty"><span class="vs-empty-icon">{svg("search", 28)}</span>'
            f'<h2 class="vs-title">{title}</h2>'
            '<p class="vs-muted">The search compares the photo with every sighting in the index and returns ranked '
            'candidates, each with its camera, synchronized time and supporting frames.</p>'
            f'<ol class="vs-steps">{steps}</ol></section>')


# ---- results: candidate cards and list ----

def score_bar(score):
    return (f'<span class="vs-score"><span class="vs-bar"><span class="vs-bar-fill" style="width:{pct(score)}"></span>'
            f'</span><span class="vs-score-value">{fmt_score(score)}</span></span>')


def card(h, thumb_url, selected=False, confirmed=False, static=False):
    """One candidate: rank, thumbnail, camera, synchronized time range, similarity. static: not selectable."""
    cls = "vs-card" + " is-selected" * selected + " is-confirmed" * confirmed + " is-static" * static
    mark = f'<span class="vs-pill vs-pill-success">{svg("check", 12)}Confirmed</span>' if confirmed else ""
    body = (f'<span class="vs-rank">{h.rank}</span>'
            f'<img class="vs-thumb" src="{esc(thumb_url(h.thumbnail))}" alt="Sighting {esc(h.sighting_id)}" loading="lazy">'
            f'<span class="vs-card-body"><span class="vs-card-title">Camera {esc(h.camera)}{mark}</span>'
            f'<span class="vs-card-time">{fmt_range(h.start_time, h.end_time)}</span>{score_bar(h.score)}</span>')
    if static:
        return f'<div class="{cls}">{body}</div>'
    return (f'<button type="button" class="{cls}" data-action="select" data-id="{esc(h.sighting_id)}" '
            f'aria-pressed="{str(selected).lower()}">{body}</button>')


def list_badge(r):
    return "No threshold" if r.threshold is None else f"{r.matches:,} above threshold"


def list_footer(s):
    r, k = s.result, len(s.result.hits)
    out = f"Showing {k} of {r.matches:,}"
    if s.rejected:
        out += f" · {len(s.rejected)} rejected"
    return out + " · scroll for more" * (k > VISIBLE_CARDS)


def candidate_list(s, thumb_url):
    cards = "".join(card(h, thumb_url, h.sighting_id == s.selected, ss.is_confirmed(s, h.sighting_id)) for h in s.result.hits)
    if not cards:
        cards = f'<p class="vs-muted vs-list-empty">All {s.result.matches:,} candidates above the threshold were rejected.</p>'
    return ('<section class="vs-list"><div class="vs-list-head"><h2 class="vs-title">Candidate sightings</h2>'
            f'<span class="vs-badge vs-badge-accent">{esc(list_badge(s.result))}</span></div>'
            '<p class="vs-sub">Ranked by similarity to the query photo</p>'
            f'<div class="vs-list-scroll" data-query="{s.current.id}">{cards}</div>'
            f'<p class="vs-foot">{esc(list_footer(s))}</p></section>')


# ---- results: sighting detail ----

def placeholder(cls="vs-ph"):
    return f'<span class="{cls}">{svg("car", 24)}</span>'


def frames_html(frames):
    """Supporting frames: [dict(frame, time, src, box)] with the box in % of the image (frame_view), or an error
    message, or None while they are not loaded."""
    if isinstance(frames, str):
        return f'<p class="vs-frames-error">Supporting frames are not available: {esc(frames)}</p>'
    figs = "".join(
        f'<figure><span class="vs-frame"><img src="{f["src"]}" alt="Frame {f["frame"]}"><span class="vs-frame-box" '
        f'style="left:{f["box"][0]:.2f}%;top:{f["box"][1]:.2f}%;width:{f["box"][2]:.2f}%;height:{f["box"][3]:.2f}%"></span></span>'
        f'<figcaption><b>Frame {f["frame"]}</b><span>{fmt_time(f["time"])}</span></figcaption></figure>' for f in frames or [])
    return f'<div class="vs-frames">{figs or placeholder() * 3}</div>'


def facts_html(pairs):
    dl = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in pairs)
    return f'<dl class="vs-facts">{dl}</dl>'


def compare_html(photo, crop_src):
    """The query photo (data URI; None when the query no longer keeps it) next to the sighting's crop."""
    query = f'<figure><img src="{photo}" alt="Query photo"><figcaption>Query photo</figcaption></figure>' if photo else ""
    return (f'<div class="vs-compare">{query}<figure><img src="{esc(crop_src)}" alt="Sighting crop">'
            '<figcaption>Sighting crop (largest box)</figcaption></figure></div>')


BTN = '<button type="button" class="vs-btn vs-btn-%s" data-action="%s" data-id="%s"%s>%s</button>'


def detail(s, frames, thumb_url):
    h = ss.selected_hit(s)
    if h is None:
        return '<section class="vs-panel vs-detail vs-detail-none"><p class="vs-muted">No candidate selected.</p></section>'
    confirmed, sid = ss.is_confirmed(s, h.sighting_id), esc(h.sighting_id)
    facts = (("Synchronized time", fmt_range(h.start_time, h.end_time)), ("Duration", fmt_duration(h.start_time, h.end_time)),
             ("Frames", f"{h.first_frame} – {h.last_frame}"), ("Scenario", h.scenario))
    ok = (BTN % ("success is-done", "confirm", sid, " disabled", svg("check", 16) + "Confirmed") if confirmed else
          BTN % ("success", "confirm", sid, "", svg("check", 16) + "Confirm match"))
    return (f'<section class="vs-panel vs-detail" data-id="{sid}"><div class="vs-detail-head"><div>'
            f'<h2 class="vs-title">Rank {h.rank} · Camera {esc(h.camera)}</h2><p class="vs-small vs-muted">Sighting {sid}</p></div>'
            f'<span class="vs-badge vs-badge-accent">Similarity {fmt_score(h.score)}</span></div>'
            f'{facts_html(facts)}'
            '<h3 class="vs-h3">Supporting frames</h3><p class="vs-caption">Frames of this sighting with the tracked vehicle box</p>'
            f'{frames_html(frames)}'
            f'<h3 class="vs-h3">Compare with the query</h3>{compare_html(s.current.photo, thumb_url(h.thumbnail))}'
            f'<div class="vs-actions">{ok}{BTN % ("secondary", "reject", sid, "", "Reject")}'
            '<p class="vs-caption">Confirmed sightings are added to the timeline. Suggested timelines are on the Timeline tab.</p></div>'
            '</section>')


# ---- results: Not found ----

def gauge(best, threshold):
    return (f'<div class="vs-gauge" role="img" aria-label="Best similarity {fmt_score(best)}, threshold {fmt_score(threshold)}">'
            f'<div class="vs-gauge-track"><span class="vs-gauge-fill" style="width:{pct(best)}"></span>'
            f'<span class="vs-gauge-tick" style="left:{pct(threshold)}"></span></div>'
            f'<div class="vs-gauge-labels"><b>Best similarity {fmt_score(best)}</b>'
            f'<span class="vs-gauge-threshold">Threshold {fmt_score(threshold)}</span></div></div>')


def not_found(s, thumb_url):
    r, best = s.result, (s.closest[0].score if s.closest else None)
    if best is None:
        msg = ("Every sighting of the selected scenario and cameras was rejected." if s.rejected and r.searched else
               "No sighting is indexed for the selected scenario and cameras.")
        extra = ""
    else:
        who = "No sighting that is not rejected" if r.matches else "No sighting"  # matches: rejected ones at or above it
        msg = (f"{who} reaches the matching threshold of {fmt_score(r.threshold)}. "
               f"The closest {'other ' * bool(r.matches)}sighting scores {fmt_score(best)}.")
        extra = gauge(best, r.threshold)
    banner = (f'<section class="vs-banner"><span class="vs-banner-icon">{svg("search-x", 22)}</span><div class="vs-banner-body">'
              f'<h2 class="vs-banner-title">Not found</h2><p>{esc(msg)}</p>'
              '<p class="vs-small vs-muted">The vehicle may not appear in the indexed footage, or the photo may differ too much '
              f'from the camera views.</p>{extra}</div></section>')
    cards = "".join(card(h, thumb_url, static=True) for h in s.closest)
    head = ('<div class="vs-closest-head"><h2 class="vs-h3">Closest sightings below the threshold</h2>'
            '<span class="vs-badge vs-badge-warning">Not reported as matches</span></div>') if cards else ""
    closest = f'<section class="vs-list vs-closest"><div class="vs-list-scroll">{cards}</div></section>' if cards else ""
    tips = "".join(f"<li>{esc(t)}</li>" for t in TRY)
    return (f'{banner}{head}<div class="vs-columns">{closest}<section class="vs-panel vs-try"><h2 class="vs-h3">What to try'
            f'</h2><ul class="vs-tips">{tips}</ul></section></div>')


def results(s, frames, thumb_url, examples=False):
    """The right side of the Search tab. frames: supporting frames of the selected sighting (see frames_html).
    thumb_url: absolute thumbnail path -> URL served by the app. examples: example photos are offered (empty state)."""
    v = ss.view(s)
    if v == "empty":
        return empty_state(examples)
    if v == "not_found":
        return f'<div class="vs-results vs-state-not-found">{not_found(s, thumb_url)}</div>'
    return (f'<div class="vs-results vs-state-results"><div class="vs-columns">{candidate_list(s, thumb_url)}'
            f'{detail(s, frames, thumb_url)}</div></div>')


# ---- Timeline tab: formatting ----

TICK_STEPS = (1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200, 10800, 21600, 43200, 86400)  # s
MAX_TICKS = 10  # most intervals on a time axis
COMPACT_LANES = 8  # a chart with more lanes than this draws lower lanes (style.css: .vs-chart.is-compact)
COMPACT_ROWS = 10  # a table with more rows than this draws lower rows (style.css: .vs-table.is-compact)
LISTED_SCORES = 3  # a footnote lists the scores of up to this many sightings, and their range beyond
TL_INTRO = ("Each suggestion links sightings that the system takes to be one vehicle, by their appearance and by "
            "synchronized time. Choose one to fill the timeline. Its sightings stay marked as suggested until they are "
            "confirmed, and any of them can be removed.")
STATUS = {"confirmed": ("Confirmed", "success"), "suggested": ("Suggested", "accent")}


def fmt_clock(seconds):
    """Synchronized time in seconds -> "hh:mm:ss" (rounded to the second), for the ticks of a time axis."""
    t = round(float(seconds))
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def fmt_span(seconds):
    """A time span: "7.6 s" below 10 s, "48 s" below a minute, "1 min 12 s", "2 h 5 min"."""
    x = max(float(seconds), 0.0)
    if x < 9.95:
        return f"{x:.1f} s"
    t = round(x)
    if t < 60:
        return f"{t} s"
    if t < 3600:
        return f"{t // 60} min" + f" {t % 60} s" * (t % 60 != 0)
    return f"{t // 3600} h" + f" {t // 60 % 60} min" * (t // 60 % 60 != 0)


def fmt_gap(reach, start):
    """Since the previous sightings, for a sighting starting at `start`: reach is the latest end time of the earlier
    sightings of its scenario (None for the first) -> "–" for the first, "overlaps" when it starts before one of the
    earlier sightings ends, else the time since the latest of them ended, "+6.1 s"."""
    if reach is None:
        return "–"
    gap = start - reach
    if gap < 0:
        return "overlaps"
    return f"+{gap:.1f} s" if gap < 60 else f"+{fmt_span(gap)}"


def since_previous(rows):
    """"Since previous sighting" of each row (fmt_gap), measured from the latest end of the earlier rows of its scenario."""
    out, scen, reach = [], None, None
    for r in rows:
        h = r.hit
        if h.scenario != scen:
            scen, reach = h.scenario, None
        out.append(fmt_gap(reach, h.start_time))
        reach = h.end_time if reach is None else max(reach, h.end_time)
    return out


def plural(n, word):
    return f"{n} {word}{'s' * (n != 1)}"


def join_and(items):
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def axis(t0, t1):
    """Time axis over [t0, t1] (s) -> (start, end, step): the smallest round step of TICK_STEPS for which the axis, from
    t0 rounded down to end t1 rounded up to the step, has at most MAX_TICKS intervals."""
    for st in TICK_STEPS:
        a, b = math.floor(t0 / st) * st, math.ceil(t1 / st) * st
        b = max(b, a + st)
        if (b - a) / st <= MAX_TICKS:
            return a, b, st
    st = TICK_STEPS[-1] * math.ceil((t1 - t0) / TICK_STEPS[-1] / MAX_TICKS + 1e-9)
    a = math.floor(t0 / st) * st
    return a, max(math.ceil(t1 / st) * st, a + st), st


def lanes(rows):
    """[(camera, [Row])] of one scenario: one lane per camera, in the order of each camera's first sighting in time."""
    by = {}
    for r in rows:
        by.setdefault(r.hit.camera, []).append(r)
    return sorted(by.items(), key=lambda kv: (min(r.hit.start_time for r in kv[1]), kv[0]))


def by_scenario(rows):
    out = {}
    for r in rows:
        out.setdefault(r.hit.scenario, []).append(r)
    return list(out.items())


def footnote(rows, threshold):
    """Note on the suggested rows that score below the threshold in force (0: no cut, no note); rows numbered from 1.
    The scores of up to LISTED_SCORES sightings are listed, the range of the scores of more."""
    if not threshold or threshold <= 0:
        return ""
    low = [(i, r.hit.score) for i, r in enumerate(rows, 1) if r.status == "suggested" and r.hit.score < threshold]
    if not low:
        return ""
    t = fmt_score(threshold)
    f = [fmt_score(x) if fmt_score(x) != t else f"{x:.3f}" for _, x in low]
    lo, hi = min(range(len(low)), key=lambda i: low[i][1]), max(range(len(low)), key=lambda i: low[i][1])
    vals = join_and(f) if len(low) <= LISTED_SCORES else f"{f[lo]} to {f[hi]}"
    nums = join_and(str(i) for i, _ in low)
    if len(low) == 1:
        return (f"Sighting {nums} scores {vals} against the photo, below the matching threshold of {t}. "
                "It is suggested because it matches the other sightings of this timeline.")
    return (f"Sightings {nums} score {vals} against the photo, below the matching threshold of {t}. "
            "They are suggested because they match the other sightings of this timeline.")


# ---- Timeline tab: HTML ----

def query_label(q):
    """"Query 2" (its number among the photos of the user in the session), or "Example · c023" for an example photo."""
    return f"Example · {q.example}" if q.example else f"Query {q.number or q.id}"


def query_thumb(q):
    if q is not None and q.thumb:
        return f'<img class="vs-tl-thumb" src="{q.thumb}" alt="Query photo">'
    return placeholder("vs-ph vs-tl-thumb")


def action_btn(kind, action, label, sid="", extra=""):
    return f'<button type="button" class="vs-btn vs-btn-{kind}{extra}" data-action="{action}" data-id="{esc(str(sid))}">{label}</button>'


def go_search(kind="secondary"):
    return action_btn(kind, "goto-search", "Go to Search")


def scope(s):
    return f"scenario {s.options.scenario}" if s.options.scenario else "all scenarios"


def query_card(s, sub, button=""):
    q = ss.latest(s)
    return (f'<section class="vs-panel vs-tl-query">{query_thumb(q)}<div class="vs-tl-query-body">'
            f'<p class="vs-strong">{esc(query_label(q))}</p><p class="vs-small vs-muted">{esc(sub)}</p></div>{button}</section>')


def notice(icon, title, text, tone=""):
    return (f'<section class="vs-panel vs-tl-notice{" is-" + tone if tone else ""}"><span class="vs-tl-notice-icon">'
            f'{svg(icon, 22)}</span><div class="vs-tl-notice-body"><h2 class="vs-h3">{esc(title)}</h2>'
            f'<p class="vs-small vs-muted">{esc(text)}</p></div>{go_search()}</section>')


def stats_html(pairs, cls="vs-stats"):
    return f'<dl class="{cls}">' + "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in pairs) + "</dl>"


def suggestion_card(sg):
    best = sg.rank == 1
    badge = '<span class="vs-badge vs-badge-accent">Best match</span>' if best else ""
    path = '<span class="vs-arrow" aria-hidden="true">→</span>'.join(f"<span>{esc(c)}</span>" for c in sg.camera_path)
    stats = (("Sightings", str(sg.num_sightings)), ("Cameras", str(sg.num_cameras)),
             ("Time span", fmt_span(sg.end_time - sg.start_time)), ("Mean similarity", fmt_score(sg.mean_similarity)))
    btn = action_btn("primary" if best else "secondary", "use", "Use this timeline", sg.group, " vs-btn-block")
    return (f'<article class="vs-panel vs-sugg{" is-best" * best}" data-group="{sg.group}"><div class="vs-sugg-head">'
            f'<h3 class="vs-h3">Suggestion {ss.LETTERS[sg.rank - 1]}</h3>{badge}</div>'
            f'<p class="vs-path" aria-label="Cameras in time order">{path}</p>{stats_html(stats)}{btn}</article>')


def suggestion_list(s):
    """State A: the query card, then the suggested timelines of the current query, or a message why there are none."""
    n = len(ss.confirmations(s))
    sub = f"{plural(n, 'confirmed sighting')} · {scope(s)}" if n else f"No sightings on the timeline yet · {scope(s)}"
    out = query_card(s, sub, action_btn("secondary", "back", "Back to timeline") if n else "")
    if s.current is None:
        return out + notice("search", "Search again to see suggested timelines",
                            "Suggestions are computed from the photo of the query, which Clear removed. Search a photo "
                            "on the Search tab to see its suggested timelines.")
    if s.suggestions is None:
        return out + notice("search", "No suggested timelines for this index",
                            "The index holds no linking of its sightings, so no timeline can be suggested. Confirm "
                            "sightings on the Search tab to build the timeline.")
    r = s.suggestions
    if not r.found:
        who = "No sighting of the selected scenario and cameras" + " that is not rejected" * bool(s.rejected)
        msg = (f"{who} scores at or above the matching threshold of {fmt_score(r.threshold)}, so there is nothing to "
               "suggest at this threshold. Lower the threshold or change the cameras on the Search tab."
               if r.threshold is not None else f"{who} is indexed, so there is nothing to suggest.")
        return out + notice("search-x", "Nothing to suggest at this threshold" if r.threshold is not None else
                            "Nothing to suggest", msg, "warning")
    cards = "".join(suggestion_card(sg) for sg in r.suggestions)
    return (out + '<section class="vs-tl-suggestions"><div class="vs-tl-title-row"><h2 class="vs-title">Suggested timelines</h2>'
            f'<span class="vs-badge vs-badge-neutral">{len(r.suggestions)} found</span></div>'
            f'<p class="vs-tl-intro">{esc(TL_INTRO)}</p><div class="vs-sugg-grid">{cards}</div></section>'
            '<section class="vs-panel vs-tl-build"><div><h2 class="vs-h3">Or build the timeline yourself</h2>'
            '<p class="vs-small vs-muted">Confirm sightings on the Search tab. Each confirmed sighting is added here, and a '
            f'suggestion can still be applied afterwards.</p></div>{go_search()}</section>')


def seen(h, t, scenarios):
    where = f"{h.scenario} {h.camera}" if scenarios > 1 else h.camera
    return f"{fmt_time(t)} · {where}"


def summary(s, rows):
    nc = sum(r.status == "confirmed" for r in rows)
    ns = len(rows) - nc
    title = f"Suggestion {s.chosen.letter}" if s.chosen is not None else "Confirmed sightings"
    counts = ", ".join(x for x in (f"{nc} confirmed" if nc else "", f"{ns} suggested" if ns else "") if x)
    sub = f"{title} · {plural(len(rows), 'sighting')} in {plural(len({(r.hit.scenario, r.hit.camera) for r in rows}), 'camera')} · {counts}"
    scen = len({r.hit.scenario for r in rows})
    first = rows[0].hit
    last = max(rows, key=lambda r: (r.hit.scenario, r.hit.end_time)).hit
    span = fmt_span(last.end_time - first.start_time) if scen == 1 else "several scenarios"
    stats = (("First seen", seen(first, first.start_time, scen)), ("Last seen", seen(last, last.end_time, scen)),
             ("Time span", span))
    pv = ss.playback_view(s)
    play = (action_btn("primary", "play", svg("play", 16) + "Play timeline") if pv == "none" else
            action_btn("secondary", "stop", "Cancel" if pv == "preparing" else "Stop playing"))
    return (f'<section class="vs-panel vs-tl-query vs-tl-summary">{query_thumb(ss.latest(s))}<div class="vs-tl-query-body">'
            f'<p class="vs-strong">{esc(query_label(ss.latest(s)))}</p><p class="vs-small vs-muted">{esc(sub)}</p></div>'
            f'{stats_html(stats, "vs-tl-stats")}<div class="vs-tl-buttons">{play}'
            f'{action_btn("secondary", "change", "Change suggestion")}</div></section>')


def block(r, a, b, selected):
    """One sighting on a lane, spanning its synchronized start to end on the axis [a, b]; anchored on the side nearer to
    the lane's edge, so that the minimum width (style.css) never pushes it out of the lane."""
    h, w = r.hit, b - a
    left, right = 100 * (h.start_time - a) / w, 100 * (b - h.end_time) / w
    pos = f"left:{left:.3f}%" if left <= right else f"right:{right:.3f}%"
    label, _ = STATUS[r.status]
    sid = esc(h.sighting_id)
    title = f"Camera {h.camera} · {fmt_range(h.start_time, h.end_time)} · similarity {fmt_score(h.score)} · {label}"
    return (f'<button type="button" class="vs-block is-{r.status}{" is-selected" * selected}" data-action="open" '
            f'data-id="{sid}" data-sid="{sid}" style="{pos};width:{max(100 - left - right, 0):.3f}%" title="{esc(title)}" '
            f'aria-label="{esc(title)}">{fmt_score(h.score)}</button>')


def chart(rows, opened, playing=False):
    """The lanes of one scenario on one time axis: ticks labelled hh:mm:ss, grid lines, one block per sighting; while
    the timeline is played, the playhead (placed by player.js at the synchronized time of the frame on screen)."""
    a, b, st = axis(min(r.hit.start_time for r in rows), max(r.hit.end_time for r in rows))
    n = round((b - a) / st)
    ticks = "".join(f'<span class="vs-tick" style="left:{100 * i / n:.3f}%">{fmt_clock(a + i * st)}</span>' for i in range(n))
    grid = "".join(f'<span class="vs-grid" style="left:{100 * i / n:.3f}%"></span>' for i in range(1, n))
    ls = lanes(rows)
    lanes_html = "".join(
        f'<div class="vs-lane"><span class="vs-lane-label">Camera {esc(cam)}</span><div class="vs-lane-track">{grid}'
        + "".join(block(r, a, b, r.hit.sighting_id == opened) for r in rs) + "</div></div>" for cam, rs in ls)
    head = ('<div class="vs-playhead" hidden><span class="vs-playhead-time"></span></div>' if playing else "")
    return (f'<div class="vs-chart{" is-compact" * (len(ls) > COMPACT_LANES)}" data-axis="{a}:{b}:{st}" '
            f'data-scenario="{esc(rows[0].hit.scenario)}"><div class="vs-axis"><span class="vs-lane-label"></span>'
            f'<div class="vs-axis-track">{ticks}</div></div>{lanes_html}{head}</div>')


def chart_card(s, rows):
    groups = by_scenario(rows)
    playing = ss.playback_view(s) == "playing"
    charts = "".join((f'<h3 class="vs-h3 vs-chart-scenario">Scenario {esc(sc)}</h3>' if len(groups) > 1 else "")
                     + chart(rs, s.opened, playing) for sc, rs in groups)
    legend = ('<div class="vs-legend"><span><i class="vs-swatch is-confirmed"></i>Confirmed</span>'
              '<span><i class="vs-swatch is-suggested"></i>Suggested</span></div>')
    sub = ("Sightings by camera, placed on synchronized time. Select a block to play the sighting." if playing else
           "Sightings by camera, placed on synchronized time. Select a block to open the sighting.")
    if len(groups) > 1:
        sub += " Times are comparable only within a scenario, so each scenario has its own axis."
    return (f'<section class="vs-panel vs-tl-card vs-chart-card"><div class="vs-tl-head"><div><h2 class="vs-title">'
            f'Cross-camera timeline</h2><p class="vs-caption">{esc(sub)}</p></div>{legend}</div>{charts}</section>')


def status_badge(status):
    label, tone = STATUS[status]
    return f'<span class="vs-badge vs-badge-{tone}">{label}</span>'


def row_actions(r):
    sid = r.hit.sighting_id
    ok = action_btn("success", "confirm", "Confirm", sid) if r.status == "suggested" else ""
    return ok + action_btn("secondary", "reject", "Remove", sid)


def table(s, rows, thumb_url):
    nc = sum(r.status == "confirmed" for r in rows)
    ns = len(rows) - nc
    badges = (f'<span class="vs-badge vs-badge-success">{nc} confirmed</span>'
              + (f'<span class="vs-badge vs-badge-accent">{ns} suggested</span>' if ns else ""))
    buttons = action_btn("secondary", "add", "Add sighting") + (action_btn("success", "confirm-all", "Confirm all") if ns else "")
    head = "".join(f"<th>{x}</th>" for x in ("#", "Sighting", "Start", "End", "Duration", "Since previous sighting",
                                             "Similarity", "Status")) + '<th><span class="vs-sr">Actions</span></th>'
    body = []
    for i, (r, gap) in enumerate(zip(rows, since_previous(rows)), 1):
        h, sid = r.hit, esc(r.hit.sighting_id)
        cell = (f'<button type="button" class="vs-row-open" data-action="open" data-id="{sid}" title="Open sighting {sid}">'
                f'<img class="vs-row-thumb" src="{esc(thumb_url(h.thumbnail))}" alt="Sighting {sid}" loading="lazy">'
                f'<span>Camera {esc(h.camera)}</span></button>')
        body.append(f'<tr class="vs-row is-{r.status}{" is-selected" * (h.sighting_id == s.opened)}" data-sid="{sid}">'
                    f'<td class="vs-num">{i}</td><td>{cell}</td><td>{fmt_time(h.start_time)}</td><td>{fmt_time(h.end_time)}</td>'
                    f'<td>{fmt_duration(h.start_time, h.end_time)}</td><td>{gap}</td><td>{fmt_score(h.score)}</td>'
                    f'<td>{status_badge(r.status)}</td><td class="vs-row-actions">{row_actions(r)}</td></tr>')
    note = footnote(rows, s.options.threshold)
    note = f'<p class="vs-tl-foot">{esc(note)}</p>' if note else ""
    return (f'<section class="vs-panel vs-tl-card vs-table-card"><div class="vs-tl-head vs-table-head"><div class="vs-tl-title-row">'
            f'<h2 class="vs-title">Sightings in order</h2>{badges}</div><div class="vs-tl-buttons">{buttons}</div></div>'
            f'<div class="vs-table-wrap"><table class="vs-table{" is-compact" * (len(rows) > COMPACT_ROWS)}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody>'
            f'</table></div>{note}</section>')


# ---- Timeline tab: playback ----

SPEEDS = (0.5, 1, 2, 4)  # playback rates offered by the player (set in the browser)
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
CARDINALS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
PREP_TEXT = ("The footage of each sighting is cut from the video of its camera, the box of the tracked vehicle is drawn "
             "on it, and the clips are joined into one video. This is done once for each sighting, so playing the "
             "timeline again starts at once.")
PREP_STATUS = {"ready": ("Ready", "success"), "preparing": ("Preparing", "accent"), "waiting": ("Waiting", "neutral"),
               "none": ("Waiting", "neutral"), "failed": ("Failed", "warning")}
PLAY_NOTE = ("Sightings play in the order of their start, each for as long as the vehicle is in view. The time between "
             "two sightings is skipped.")


def ordinal(i):
    return ORDINALS[i - 1] if i <= len(ORDINALS) else f"{i}{'th' if 10 <= i % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th')}"


def cardinal(n):
    return CARDINALS[n - 1] if 1 <= n <= len(CARDINALS) else str(n)


def place(i, n):
    """Where the i-th of n sightings (from 1) is: "the third of five on this timeline"."""
    return "the only sighting on this timeline" if n == 1 else f"the {ordinal(i)} of {cardinal(n)} on this timeline"


def fmt_after(gap):
    """Time between the end of one sighting and the start of the next: "7.6 s", "1 min 12 s"."""
    return f"{gap:.1f} s" if gap < 60 else fmt_span(gap)


def ctl(action, icon, label, disabled=False):
    return (f'<button type="button" class="vs-ctl" data-player="{action}" aria-label="{label}" title="{label}"'
            f'{" disabled" * disabled}>{icon}</button>')


def speed_select(disabled=False):
    opts = "".join(f'<option value="{x:g}"{" selected" * (x == 1)}>{x:g}×</option>' for x in SPEEDS)
    return f'<select class="vs-speed" aria-label="Playback speed"{" disabled" * disabled}>{opts}</select>'


def controls(pos, time_text="", disabled=False):
    """Previous, play/pause and next sighting, the position, the time within the sighting and the speed."""
    toggle = svg("pause", 16, "vs-icon-pause") + svg("play", 16, "vs-icon-play")
    return (f'<div class="vs-controls">{ctl("prev", svg("skip-back", 16), "Previous sighting", disabled)}'
            f'{ctl("toggle", toggle, "Play or pause", disabled)}{ctl("next", svg("skip-forward", 16), "Next sighting", disabled)}'
            f'<span class="vs-player-pos">{esc(pos)}</span><span class="vs-player-time">{esc(time_text)}</span>'
            f'{speed_select(disabled)}</div>')


def up_next(rows, i):
    """The next two sightings after row i, with the time from the end of the one before."""
    items = []
    for j in range(i + 1, min(i + 3, len(rows))):
        h, prev = rows[j].hit, rows[j - 1].hit
        before = "this sighting" if j == i + 1 else f"sighting {j}"
        if h.scenario != prev.scenario:
            when = f"in scenario {h.scenario}"
        elif h.start_time < prev.end_time:
            when = f"overlaps {before}"
        else:
            when = f"starts {fmt_after(h.start_time - prev.end_time)} after {before} ends"
        items.append(f'<li><span class="vs-num-badge">{j + 1}</span><b>Camera {esc(h.camera)}</b>'
                     f'<span class="vs-muted">{fmt_time(h.start_time)}</span><span class="vs-next-when">{esc(when)}</span></li>')
    body = f'<ol class="vs-next-list">{"".join(items)}</ol>' if items else \
        '<p class="vs-small vs-muted">This is the last sighting of the timeline.</p>'
    return f'<div class="vs-next"><h3 class="vs-h3">Up next</h3>{body}</div>'


def now_playing(rows, gaps, i, current):
    """"Now playing" for row i: camera, status, place on the timeline, facts, Confirm and Remove, the next sightings.
    One panel per sighting; player.js shows the one on screen."""
    r = rows[i]
    h, sid = r.hit, esc(r.hit.sighting_id)
    facts = (("Synchronized time", fmt_range(h.start_time, h.end_time)), ("Duration", fmt_duration(h.start_time, h.end_time)),
             ("Since previous", gaps[i]), ("Similarity", fmt_score(h.score)))
    return (f'<div class="vs-now{" is-current" * current}" data-now="{i}"><div class="vs-now-head"><h2 class="vs-title">'
            f'Now playing · Camera {esc(h.camera)}</h2>{status_badge(r.status)}</div>'
            f'<p class="vs-small vs-muted">Sighting {sid} · {place(i + 1, len(rows))}</p>{stats_html(facts, "vs-stats vs-now-facts")}'
            f'<div class="vs-now-actions">{row_actions(r)}</div>{up_next(rows, i)}</div>')


def playing_card(s, rows):
    """The player with the video of the timeline and "Now playing". The video carries its clip table (data-clips):
    player.js maps the time of the video to the sighting on screen and its synchronized time, without the server."""
    v = s.playback.video
    by = {r.hit.sighting_id: i for i, r in enumerate(rows)}
    if [c["sid"] for c in v["clips"]] != [r.hit.sighting_id for r in rows]:  # not the video of these rows
        return preparing_card(s, rows, None)
    c0, n = v["clips"][0], len(rows)
    gaps = since_previous(rows)
    data = esc(json.dumps(v["clips"], separators=(",", ":")))
    screen = (f'<div class="vs-screen"><video class="vs-video" src="{esc(v["url"])}" data-key="{esc(v["key"])}" muted '
              f'playsinline preload="auto"></video><span class="vs-screen-label"><b class="vs-screen-camera">Camera '
              f'{esc(c0["camera"])}</b><span class="vs-screen-time">{fmt_time(c0["time"])}</span></span></div>')
    dur = fmt_duration(rows[0].hit.start_time, rows[0].hit.end_time)
    player = (f'<div class="vs-player" data-key="{esc(v["key"])}" data-clips="{data}">{screen}'
              '<div class="vs-progress" data-player="seek" title="Position in the sighting"><span class="vs-progress-fill">'
              f'</span></div>{controls(f"Sighting 1 of {n}", f"0.0 s / {dur}")}</div>')
    panels = "".join(now_playing(rows, gaps, by[c["sid"]], k == 0) for k, c in enumerate(v["clips"]))
    return (f'<section class="vs-panel vs-tl-card vs-player-card is-playing">{player}<div class="vs-now-list">{panels}'
            f'<p class="vs-caption vs-now-note">{esc(PLAY_NOTE)}</p></div></section>')


def preparing_card(s, rows, progress):
    """The player while the video is prepared (each sighting Ready, Preparing or Waiting) or when it cannot be made.
    progress: (status, frames done, frames) per sighting of s.playback.ids, or None (all waiting)."""
    pb = s.playback
    by = {r.hit.sighting_id: r for r in rows}
    hits = [by[i].hit for i in pb.ids if i in by]
    n = len(hits)
    progress = progress if progress is not None and len(progress) == n else [("waiting", 0, 1)] * n
    done = sum(min(d, t) for _, d, t in progress) / max(1, sum(t for _, _, t in progress))
    pending = [i for i, (st, _, _) in enumerate(progress) if st != "ready"]
    k = pending[0] + 1 if pending else n
    if pb.error is not None:
        screen = (f'<div class="vs-screen is-wait is-failed">{svg("circle-alert", 24)}<b>The video cannot be prepared</b>'
                  f'<span>{esc(pb.error)}</span></div>')
        title, badge, pos = "The video cannot be prepared", "", "Not prepared"
    else:
        sub = f"Sighting {k} of {n}" if pending else "Joining the clips"
        screen = (f'<div class="vs-screen is-wait">{svg("loader-circle", 24, "vs-spinner")}<b>Preparing the video</b>'
                  f'<span>{sub}</span></div>')
        badge = "First play of this timeline" if pb.reason == "play" else "The timeline changed"
        title, pos = "Preparing the video", f"Preparing {k} of {n}"
    items = "".join(
        f'<li><span class="vs-num-badge">{i}</span><b>Camera {esc(h.camera)}</b><span class="vs-muted">'
        f'{fmt_range(h.start_time, h.end_time)}</span><span class="vs-badge vs-badge-{PREP_STATUS[st][1]}">{PREP_STATUS[st][0]}'
        '</span></li>' for i, (h, (st, _, _)) in enumerate(zip(hits, progress), 1))
    head = f'<h2 class="vs-title">{title}</h2>' + (f'<span class="vs-badge vs-badge-neutral">{badge}</span>' if badge else "")
    foot = ("Stop playing closes the player; Play timeline tries again." if pb.error is not None else
            "The video starts by itself when every sighting is ready.")
    return (f'<section class="vs-panel vs-tl-card vs-player-card is-preparing"><div class="vs-player is-preparing">{screen}'
            f'<div class="vs-progress"><span class="vs-progress-fill" style="width:{100 * done:.1f}%"></span></div>'
            f'{controls(pos, disabled=True)}</div><div class="vs-prep"><div class="vs-now-head">{head}</div>'
            f'<p class="vs-small vs-muted">{esc(PREP_TEXT)}</p><ol class="vs-prep-list">{items}</ol>'
            f'<p class="vs-caption">{foot}</p></div></section>')


def player_card(s, rows, progress=None):
    """The player of the timeline: "" when it is not played."""
    v = ss.playback_view(s)
    if v == "none":
        return ""
    return playing_card(s, rows) if v == "playing" else preparing_card(s, rows, progress)


def timeline_detail(s, r, frames, thumb_url):
    """The opened sighting of the timeline: facts, supporting frames, the comparison with the query photo (while the
    query keeps it), Confirm (suggested only), Remove and a close control."""
    h, sid = r.hit, esc(r.hit.sighting_id)
    facts = (("Start", fmt_time(h.start_time)), ("End", fmt_time(h.end_time)), ("Duration", fmt_duration(h.start_time, h.end_time)),
             ("Frames", f"{h.first_frame} – {h.last_frame}"), ("Scenario", h.scenario))
    q = ss.latest(s)
    actions = (BTN % ("success", "confirm", sid, "", svg("check", 16) + "Confirm") if r.status == "suggested" else "")
    actions += BTN % ("secondary", "reject", sid, "", "Remove")
    caption = ("Confirm keeps the sighting on the timeline as confirmed. Remove rejects it for this query, also on the Search tab."
               if r.status == "suggested" else "Remove rejects the sighting for this query, also on the Search tab.")
    return (f'<section class="vs-panel vs-detail vs-tl-detail" data-id="{sid}"><div class="vs-detail-head"><div>'
            f'<h2 class="vs-title">Camera {esc(h.camera)}</h2><p class="vs-small vs-muted">Sighting {sid}</p></div>'
            f'<div class="vs-tl-detail-badges">{status_badge(r.status)}<span class="vs-badge vs-badge-accent">Similarity '
            f'{fmt_score(h.score)}</span><button type="button" class="vs-icon-btn vs-tl-close" data-action="close" '
            f'aria-label="Close the sighting">{svg("x", 18)}</button></div></div>{facts_html(facts)}'
            '<div class="vs-tl-detail-body"><div><h3 class="vs-h3">Supporting frames</h3><p class="vs-caption">Frames of this '
            f'sighting with the tracked vehicle box</p>{frames_html(frames)}</div><div><h3 class="vs-h3">Compare with the query'
            f'</h3>{compare_html(q.photo if q is not None else None, thumb_url(h.thumbnail))}</div></div>'
            f'<div class="vs-actions">{actions}<p class="vs-caption">{esc(caption)}</p></div></section>')


def timeline_filled(s, frames, thumb_url, progress=None):
    """State B: summary, the player while the timeline is played, chart(s), the opened sighting, the table of sightings
    in order."""
    rows = ss.timeline_rows(s)
    r = ss.opened_row(s)
    return (summary(s, rows) + player_card(s, rows, progress) + chart_card(s, rows)
            + (timeline_detail(s, r, frames, thumb_url) if r is not None else "") + table(s, rows, thumb_url))


def timeline(s, frames=None, thumb_url=lambda p: p, progress=None):
    """The Timeline tab. frames: supporting frames of the opened sighting (see frames_html). thumb_url: absolute
    thumbnail path -> URL served by the app. progress: while the video is prepared, (status, frames done, frames) of
    each sighting of s.playback.ids (status "ready", "preparing", "waiting", "failed" or "none")."""
    v = ss.timeline_view(s)
    if v == "none":
        body = (f'<section class="vs-panel vs-empty vs-tl-empty"><span class="vs-empty-icon">{svg("search", 28)}</span>'
                '<h2 class="vs-title">No query yet</h2><p class="vs-muted">Search for a vehicle on the Search tab. Its '
                'suggested timelines appear here, and the sightings confirmed for it are placed on synchronized time, '
                f'across cameras.</p>{go_search("primary")}</section>')
    elif v == "list":
        body = suggestion_list(s)
    else:
        body = timeline_filled(s, frames, thumb_url, progress)
    return f'<div class="vs-timeline vs-tl-{v}">{body}</div>'
