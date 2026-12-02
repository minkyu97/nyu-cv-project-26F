"""HTML of the custom-rendered parts of the screen and the formatting of times and scores: pure functions of the session
state, testable without Gradio and without a model. Styles are in style.css (classes vs-*), colours in tokens.css.

  header(manifest)                                   name, tagline and the facts of the index
  results(s, frames, thumb_url)                      the right side of the Search tab in its three states
  timeline(s)                                        placeholder of the Timeline tab with the confirmed sightings
  photo_caption(size)                                the line under the query photo
  fmt_time(seconds)                                  synchronized time as hh:mm:ss.s
"""
import base64
import html
import io

import numpy as np
from PIL import Image

import session as ss
from icons import svg

VISIBLE_CARDS = 6  # candidate cards that fit the list without scrolling (style.css: .vs-list-scroll)
MODEL_LABELS = {"siglip2_b_256": "SigLIP2-B 256", "siglip2_b_384": "SigLIP2-B 384"}
STEPS = ("Upload one photo of the vehicle", "Review the ranked candidate sightings",
         "Confirm matches, or pick a suggested timeline")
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


# ---- header, query panel, timeline ----

def header(manifest):
    n, k = len(manifest["cameras"]), manifest["counts"]["sightings"]
    facts = [", ".join(manifest["scenarios"]), f"{n} camera{'s' * (n != 1)}", f"{k:,} sighting{'s' * (k != 1)}",
             f"Re-ID: {model_label(manifest)}"]
    chips = "".join(f'<span class="vs-chip">{esc(f)}</span>' for f in facts)
    return ('<header class="vs-header"><div><h1 class="vs-page-title">Vehicle Search</h1>'
            '<p class="vs-tagline">Find a vehicle across cameras from a single photo · CityFlowV2</p></div>'
            f'<div class="vs-facts-row" aria-label="Loaded index"><span class="vs-facts-label">Index</span>{chips}</div></header>')


def panel_title(text):
    return f'<h2 class="vs-panel-title">{esc(text)}</h2>'


def help_text(text):
    return f'<p class="vs-help">{esc(text)}</p>'


def photo_caption(size):
    """Line under the query photo: its size in pixels (after cropping) and a button that removes it; empty without a photo."""
    if size is None:
        return '<div class="vs-photo-caption is-empty"></div>'
    return (f'<div class="vs-photo-caption"><span>Photo to search</span><span class="vs-muted">{size[0]} × {size[1]}</span>'
            f'<button type="button" class="vs-icon-btn" data-action="remove" aria-label="Remove the photo">{svg("x", 16)}</button></div>')


def threshold_help(manifest_threshold):
    base = "Sightings below this similarity are not reported."
    if manifest_threshold is None:
        return f"{base} No default is set for this index; 0 is no cut."
    return f"{base} The default is set on validation data."


def timeline(s):
    items = "".join(f'<li><code>{esc(c.sighting_id)}</code><span class="vs-muted"> · query {c.query}</span></li>'
                    for c in s.confirmed)
    n = len(s.confirmed)
    body = (f'<p class="vs-strong">{n} confirmed sighting{"s" * (n != 1)}</p><ol class="vs-confirmed">{items}</ol>' if n else
            '<p class="vs-muted">No sighting is confirmed yet. Confirm matches on the Search tab.</p>')
    return ('<section class="vs-panel vs-timeline"><h2 class="vs-title">Timeline</h2>'
            '<p>The timeline lists the confirmed sightings of a vehicle in synchronized time, across cameras. '
            'It is not part of this version of the demo yet; the confirmed sightings are kept for it, in confirmation order.</p>'
            f'{body}</section>')


# ---- results: empty state ----

def empty_state():
    steps = "".join(f'<li><span class="vs-step">{i}</span>{esc(t)}</li>' for i, t in enumerate(STEPS, 1))
    return (f'<section class="vs-panel vs-empty"><span class="vs-empty-icon">{svg("search", 28)}</span>'
            '<h2 class="vs-title">Upload a photo to start</h2>'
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


def detail(s, frames, thumb_url):
    h = ss.selected_hit(s)
    if h is None:
        return '<section class="vs-panel vs-detail vs-detail-none"><p class="vs-muted">No candidate selected.</p></section>'
    confirmed, sid = ss.is_confirmed(s, h.sighting_id), esc(h.sighting_id)
    facts = (("Synchronized time", fmt_range(h.start_time, h.end_time)), ("Duration", fmt_duration(h.start_time, h.end_time)),
             ("Frames", f"{h.first_frame} – {h.last_frame}"), ("Scenario", h.scenario))
    dl = "".join(f"<div><dt>{k}</dt><dd>{esc(v)}</dd></div>" for k, v in facts)
    btn = f'<button type="button" class="vs-btn vs-btn-%s" data-action="%s" data-id="{sid}"%s>%s</button>'
    ok = (btn % ("success is-done", "confirm", " disabled", svg("check", 16) + "Confirmed") if confirmed else
          btn % ("success", "confirm", "", svg("check", 16) + "Confirm match"))
    return (f'<section class="vs-panel vs-detail" data-id="{sid}"><div class="vs-detail-head"><div>'
            f'<h2 class="vs-title">Rank {h.rank} · Camera {esc(h.camera)}</h2><p class="vs-small vs-muted">Sighting {sid}</p></div>'
            f'<span class="vs-badge vs-badge-accent">Similarity {fmt_score(h.score)}</span></div>'
            f'<dl class="vs-facts">{dl}</dl>'
            '<h3 class="vs-h3">Supporting frames</h3><p class="vs-caption">Frames of this sighting with the tracked vehicle box</p>'
            f'{frames_html(frames)}'
            '<h3 class="vs-h3">Compare with the query</h3><div class="vs-compare">'
            f'<figure><img src="{s.current.photo}" alt="Query photo"><figcaption>Query photo</figcaption></figure>'
            f'<figure><img src="{esc(thumb_url(h.thumbnail))}" alt="Sighting crop">'
            '<figcaption>Sighting crop (largest box)</figcaption></figure></div>'
            f'<div class="vs-actions">{ok}{btn % ("secondary", "reject", "", "Reject")}'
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
        msg, extra = "No sighting is indexed for the selected scenario and cameras.", ""
    else:
        msg = (f"No sighting reaches the matching threshold of {fmt_score(r.threshold)}. "
               f"The closest sighting scores {fmt_score(best)}.")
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


def results(s, frames, thumb_url):
    """The right side of the Search tab. frames: supporting frames of the selected sighting (see frames_html).
    thumb_url: absolute thumbnail path -> URL served by the app."""
    v = ss.view(s)
    if v == "empty":
        return empty_state()
    if v == "not_found":
        return f'<div class="vs-results vs-state-not-found">{not_found(s, thumb_url)}</div>'
    return (f'<div class="vs-results vs-state-results"><div class="vs-columns">{candidate_list(s, thumb_url)}'
            f'{detail(s, frames, thumb_url)}</div></div>')
