"""Formatting and the HTML of the header, the empty state, the candidate cards and list, the sighting detail, the
"Not found" banner and gauge, and the Timeline placeholder; pure functions, no Gradio, no model."""
import base64
import io
import re

import numpy as np
import pytest
from conftest import Q, thumb_url
from PIL import Image

import render
import session as ss
from icons import SHAPES, css_url, svg


def searched(idx, **opts):
    return ss.search(ss.Session(), idx, Q, "data:image/jpeg;base64,QUERY", ss.Options(**opts))


FRAMES = [dict(frame=f, time=t, src=f"data:image/jpeg;base64,F{f}", box=(40.0, 30.0, 20.0, 25.5))
          for f, t in ((101, 10.0), (106, 10.5), (112, 11.1))]


@pytest.mark.parametrize("sec, text", [(0, "00:00:00.0"), (83.4, "00:01:23.4"), (59.96, "00:01:00.0"), (91.94, "00:01:31.9"),
                                       (3725.26, "01:02:05.3"), (36000, "10:00:00.0")])
def test_fmt_time(sec, text):
    assert render.fmt_time(sec) == text


def test_formats():
    assert render.fmt_range(83.4, 91.9) == "00:01:23.4 – 00:01:31.9"
    assert render.fmt_duration(83.4, 91.9) == "8.5 s" and render.fmt_score(0.8449) == "0.84"
    assert render.pct(0.41) == "41.0%" and render.pct(-0.2) == "0.0%" and render.pct(1.3) == "100.0%"


def test_model_label_and_header(idx):
    m = idx.manifest
    assert render.model_label(m) == "SigLIP2-B 384, fine-tuned"
    assert render.model_label({"models": {"embedder": {"name": "siglip2_b_256"}}}) == "SigLIP2-B 256"
    assert render.model_label({"models": {"embedder": {"name": "other"}}}) == "other"
    h = render.header(m)
    assert "Vehicle Search" in h and "Find a vehicle across cameras from a single photo" in h
    chips = re.findall(r'<span class="vs-chip">([^<]*)</span>', h)
    assert chips == ["S05, S02", "5 cameras", "9 sightings", "Re-ID: SigLIP2-B 384, fine-tuned"]
    assert render.scenario_label(m, "S05") == "S05 · 4 cameras" and render.scenario_label(m, "S02") == "S02 · 1 camera"


def test_empty_state_and_helpers():
    h = render.empty_state()
    assert "Upload a photo to start" in h and h.count('class="vs-step"') == 3
    assert "Confirm matches, or pick a suggested timeline" in h
    assert "No default is set for this index" in render.threshold_help(None)
    assert "The default is set on validation data" in render.threshold_help(0.62)
    assert "is-empty" in render.photo_caption(None)
    c = render.photo_caption((378, 216))
    assert "378 × 216" in c and 'data-action="remove"' in c


def test_card(idx):
    s = searched(idx, top_k=3)
    h = s.result.hits[0]
    c = render.card(h, thumb_url, selected=True)
    assert c.startswith("<button") and 'data-action="select"' in c and f'data-id="{h.sighting_id}"' in c
    assert 'class="vs-card is-selected"' in c and 'aria-pressed="true"' in c
    assert '<span class="vs-rank">1</span>' in c and "Camera c010" in c and "00:00:10.0 – 00:00:11.1" in c
    assert 'style="width:95.0%"' in c and ">0.95<" in c and f'src="/file={h.thumbnail}"' in c
    assert "Confirmed" not in c
    c = render.card(h, thumb_url, confirmed=True)
    assert "is-confirmed" in c and "Confirmed" in c and "is-selected" not in c
    c = render.card(h, thumb_url, static=True)
    assert c.startswith('<div class="vs-card is-static"') and "data-action" not in c


def test_candidate_list(idx):
    s = searched(idx, top_k=8)
    ss.confirm(s, ss.listed(s)[1])
    h = render.candidate_list(s, thumb_url)
    assert h.count("<button") == 8 and h.count("is-selected") == 1 and h.count("is-confirmed") == 1
    assert "No threshold" in h and "Showing 8 of 9 · scroll for more" in h and f'data-query="{s.current.id}"' in h
    s = searched(idx, top_k=10, threshold=0.6)
    ss.reject(s, idx, ss.listed(s)[0])
    h = render.candidate_list(s, thumb_url)
    assert "6 above threshold" in h and "Showing 5 of 6 · 1 rejected" in h and "scroll for more" not in h
    for sid in ss.listed(s):
        ss.reject(s, idx, sid)
    assert "All 6 candidates above the threshold were rejected" in render.candidate_list(s, thumb_url)


def test_detail(idx):
    s = searched(idx, top_k=3)
    ss.select(s, ss.listed(s)[1])
    h = ss.selected_hit(s)
    d = render.detail(s, FRAMES, thumb_url)
    assert f"Rank 2 · Camera {h.camera}" in d and f"Sighting {h.sighting_id}" in d and "Similarity 0.90" in d
    facts = dict(re.findall(r"<dt>([^<]*)</dt><dd>([^<]*)</dd>", d))
    assert facts == {"Synchronized time": "00:00:05.0 – 00:00:06.1", "Duration": "1.1 s", "Frames": "51 – 62", "Scenario": "S02"}
    assert d.count("<figure>") == 5 and "Frame 106" in d and "00:00:10.5" in d  # three frames, query photo, sighting crop
    assert 'style="left:40.00%;top:30.00%;width:20.00%;height:25.50%"' in d
    assert 'src="data:image/jpeg;base64,QUERY"' in d and f'src="/file={h.thumbnail}"' in d
    assert 'data-action="confirm"' in d and "Confirm match" in d and 'data-action="reject"' in d and "disabled" not in d
    ss.confirm(s, h.sighting_id)
    d = render.detail(s, FRAMES, thumb_url)
    assert "Confirmed</button>" in d and "disabled" in d
    assert "Supporting frames are not available: video missing" in render.detail(s, "video missing", thumb_url)
    assert render.detail(s, None, thumb_url).count('class="vs-ph"') == 3  # placeholders while not loaded
    ss.clear(s)
    s = searched(idx, top_k=1, threshold=0.99)
    assert "No candidate selected" in render.detail(s, None, thumb_url)


def test_not_found_banner_gauge_and_closest(idx):
    s = searched(idx, top_k=10, threshold=0.97)
    h = render.results(s, None, thumb_url)
    assert "vs-state-not-found" in h and ">Not found<" in h
    assert "No sighting reaches the matching threshold of 0.97. The closest sighting scores 0.95." in h
    assert 'class="vs-gauge-fill" style="width:95.0%"' in h and 'class="vs-gauge-tick" style="left:97.0%"' in h
    assert "Best similarity 0.95" in h and "Threshold 0.97" in h
    assert h.count('class="vs-card is-static"') == 3 and "Not reported as matches" in h and "data-action" not in h
    assert "What to try" in h and h.count("<li>") == 3
    s = searched(idx, top_k=10, scenario="S02", cameras=("c006",), threshold=0.97)
    s.closest = []  # nothing indexed for the filters
    h = render.results(s, None, thumb_url)
    assert "No sighting is indexed for the selected scenario and cameras" in h and "vs-gauge" not in h


def test_results_dispatch_on_the_view(idx):
    s = ss.Session()
    assert "Upload a photo to start" in render.results(s, None, thumb_url)
    ss.search(s, idx, Q, "data:x", ss.Options(top_k=2))
    h = render.results(s, FRAMES, thumb_url)
    assert "vs-state-results" in h and "Candidate sightings" in h and "vs-detail" in h


def test_timeline(idx):
    s = ss.Session()
    assert "No sighting is confirmed yet" in render.timeline(s)
    s = searched(idx, top_k=3)
    ss.confirm(s, ss.listed(s)[0])
    ss.search(s, idx, Q, "data:x", ss.Options(top_k=3))
    ss.confirm(s, ss.listed(s)[2])
    t = render.timeline(s)
    assert "2 confirmed sightings" in t
    assert re.findall(r"<code>([^<]*)</code><span[^>]*> · query (\d)", t) == [(ss.listed(s)[0], "1"), (ss.listed(s)[2], "2")]


def test_escaping(idx):
    s = searched(idx, top_k=1)
    h = s.result.hits[0]
    h.camera = "<c&1>"
    assert "Camera &lt;c&amp;1&gt;" in render.card(h, thumb_url)


def test_truncated():
    assert not render.truncated((3, 3, 100, 100), 1920, 1080)
    assert render.truncated((2, 500, 100, 100), 1920, 1080) and render.truncated((500, -10, 100, 100), 1920, 1080)
    assert render.truncated((1818, 500, 100, 100), 1920, 1080) and not render.truncated((1817, 500, 100, 100), 1920, 1080)
    assert render.truncated((500, 978, 100, 100), 1920, 1080) and not render.truncated((500, 977, 100, 100), 1920, 1080)


def test_frame_choice_prefers_untruncated_embedding_frames():
    ok, edge = (500, 400, 200, 150), (0, 400, 200, 150)
    ef = [91, 96, 100, 105, 109, 114, 118, 123, 127, 132]
    boxes = {f: ok for f in ef}
    assert render.frame_choice(ef, boxes, 1920, 1080) == [91, 114, 132]  # first, middle, last
    assert render.frame_choice(list(reversed(ef)), boxes, 1920, 1080) == [91, 114, 132]  # time order
    boxes.update({123: edge, 127: edge, 132: edge})  # the vehicle leaves at the border
    assert render.frame_choice(ef, boxes, 1920, 1080) == [91, 105, 118]  # among 91 .. 118
    boxes = {f: edge for f in ef} | {100: ok, 109: ok}  # two untruncated frames: all embedding frames
    assert render.frame_choice(ef, boxes, 1920, 1080) == [91, 114, 132]
    assert render.frame_choice([7, 9], {7: ok, 9: ok}, 1920, 1080) == [7, 9] and render.frame_choice([], {}, 1920, 1080) == []


@pytest.mark.parametrize("box", [(900, 500, 120, 80), (0, 0, 60, 40), (1880, 1040, 40, 40), (100, 100, 1800, 900)])
def test_frame_window_is_16_9_inside_the_frame_around_the_box(box):
    x0, y0, w, h = render.frame_window(box, 1920, 1080)
    assert abs(w / h - 16 / 9) < 1e-9 and 0 <= x0 and 0 <= y0 and x0 + w <= 1920 + 1e-9 and y0 + h <= 1080 + 1e-9
    bx, by, bw, bh = box
    assert x0 <= bx and y0 <= by and bx + bw <= x0 + w + 1e-9 and by + bh <= y0 + h + 1e-9  # the box is inside
    assert w >= 480 or w == 1920


def test_frame_window_on_a_4_3_frame():
    x0, y0, w, h = render.frame_window((600, 400, 400, 300), 1280, 960)
    assert w <= 1280 and abs(w / h - 16 / 9) < 1e-9 and y0 + h <= 960


def test_frame_view_and_jpeg_uri():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[500:580, 900:1020] = 255  # the vehicle
    im, (left, top, w, h) = render.frame_view(img, (900, 500, 120, 80), out_width=640)
    assert im.size == (640, 360)
    cx, cy = (left + w / 2) / 100 * 640, (top + h / 2) / 100 * 360
    assert np.asarray(im)[round(cy), round(cx)].min() > 200  # the box percentages point at the vehicle
    uri = render.jpeg_uri(im, 320)
    assert uri.startswith("data:image/jpeg;base64,")
    assert Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).size == (320, 180)


def test_icons():
    assert set(SHAPES) == {"search", "upload", "x", "chevron-down", "check", "car", "search-x"}
    s = svg("check", 12, "c")
    assert s.startswith('<svg class="c"') and 'width="12"' in s and 'stroke="currentColor"' in s and SHAPES["check"] in s
    assert css_url("search").startswith('url("data:image/svg+xml,%3Csvg')
