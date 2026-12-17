"""Formatting and the HTML of the header, the empty state, the candidate cards and list, the sighting detail, the
"Not found" banner and gauge, and the Timeline tab (its messages, the suggestion cards, the summary, the chart, the
table, the footnote and the opened sighting); pure functions, no Gradio, no model."""
import base64
import html
import io
import json
import re
from dataclasses import replace

import numpy as np
import pytest
from conftest import Q, SIGHTINGS, thumb_url
from PIL import Image

import render
import session as ss
from icons import SHAPES, css_url, svg
from vehicle_search.index import sighting_id

IDS = [sighting_id(s, c, t) for s, c, t, *_ in SIGHTINGS]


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
    assert "378 × 216" in c and 'data-action="remove"' in c and "Photo to search" in c
    assert render.photo_help() == render.help_text("Crop the photo closely to one vehicle.")


EXAMPLES = [dict(id=f"s05_{c}_{v}", scenario="S05", camera=c, path=f"/ex/s05_{c}_{v}.jpg")
            for c, v in (("c010", 1), ("c016", 2), ("c020", 3), ("c023", 4), ("c029", 5), ("c033", 6))]


def test_example_gallery():
    g = render.example_gallery(EXAMPLES, None, thumb_url)
    assert g.count('class="vs-example"') == 6 and g.count('data-action="example"') == 6 and "is-selected" not in g
    assert "Or try an example" in g and "Vehicles cut from the S05 videos. Pick one to search with it." in g
    assert 'data-id="s05_c023_4"' in g and 'src="/file=/ex/s05_c023_4.jpg"' in g and "<span>c023</span>" in g
    assert re.findall(r"<span>(c\d+)</span>", g) == ["c010", "c016", "c020", "c023", "c029", "c033"]  # in the file's order
    g = render.example_gallery(EXAMPLES, "s05_c023_4", thumb_url)
    assert g.count("is-selected") == 1 and 'class="vs-example is-selected" data-action="example" data-id="s05_c023_4" ' \
        'aria-pressed="true"' in g and g.count('aria-pressed="false"') == 5
    assert render.example_gallery([], None, thumb_url) == ""  # another index: no gallery
    odd = [dict(id='x"><b>', scenario="S<05>", camera="c<1>", path="/ex/a.jpg")]
    assert "<b>" not in render.example_gallery(odd, None, thumb_url) and "c&lt;1&gt;" in render.example_gallery(odd, None, thumb_url)


def test_photo_panel_and_empty_state_with_examples(idx):
    c = render.photo_caption((362, 201), "c023")
    assert "Example · camera c023" in c and "362 × 201" in c and 'data-action="remove"' in c
    assert "A crop from camera c023 of the indexed videos, so its own sighting in c023 ranks first." in render.photo_help("c023")
    h = render.empty_state(examples=True)
    assert "Upload a photo or pick an example" in h and "Upload a photo of the vehicle, or pick an example" in h
    assert h.count('class="vs-step"') == 3 and "Upload one photo" not in h
    assert render.results(ss.Session(), None, thumb_url, examples=True) == h
    assert "Upload a photo to start" in render.results(ss.Session(), None, thumb_url)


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


def test_not_found_after_rejecting_every_match(idx):
    s = searched(idx, top_k=10, scenario="S05", threshold=0.75)
    for sid in ss.listed(s):
        ss.reject(s, idx, sid)
    h = render.results(s, None, thumb_url)
    assert "vs-state-not-found" in h and h.count('class="vs-card is-static"') == 3
    assert ("No sighting that is not rejected reaches the matching threshold of 0.75. The closest other sighting scores "
            "0.70.") in h
    s = searched(idx, top_k=10, scenario="S02")  # one sighting, no cut
    ss.reject(s, idx, ss.listed(s)[0])
    h = render.results(s, None, thumb_url)
    assert "Every sighting of the selected scenario and cameras was rejected." in h and "vs-card" not in h


def test_results_dispatch_on_the_view(idx):
    s = ss.Session()
    assert "Upload a photo to start" in render.results(s, None, thumb_url)
    ss.search(s, idx, Q, "data:x", ss.Options(top_k=2))
    h = render.results(s, FRAMES, thumb_url)
    assert "vs-state-results" in h and "Candidate sightings" in h and "vs-detail" in h


# ---- Timeline tab ----

def test_timeline_formats():
    assert render.fmt_clock(83.6) == "00:01:24" and render.fmt_clock(3725) == "01:02:05"
    spans = [(7.6, "7.6 s"), (9.94, "9.9 s"), (9.96, "10 s"), (48.4, "48 s"), (59.6, "1 min"), (72, "1 min 12 s"),
             (3725, "1 h 2 min"), (7200, "2 h"), (-1, "0.0 s")]
    assert [render.fmt_span(x) for x, _ in spans] == [y for _, y in spans]
    assert render.fmt_gap(None, 10.0) == "–"
    assert render.fmt_gap(17.3, 23.4) == "+6.1 s" and render.fmt_gap(17.3, 15.0) == "overlaps"
    assert render.fmt_gap(17.3, 147.3) == "+2 min 10 s"
    assert render.join_and(["2"]) == "2" and render.join_and(["2", "3", "5"]) == "2, 3 and 5"
    assert render.plural(1, "sighting") == "1 sighting" and render.plural(2, "camera") == "2 cameras"


@pytest.mark.parametrize("t0, t1, axis", [(69.7, 142.0, (60, 150, 10)), (10.0, 10.5, (10, 11, 1)), (10.0, 61.1, (10, 70, 10)),
                                          (0, 3600, (0, 3600, 600)), (5.0, 5.0, (5, 6, 1)), (100, 1000, (0, 1080, 120))])
def test_axis_has_round_steps(t0, t1, axis):
    a, b, st = render.axis(t0, t1)
    assert (a, b, st) == axis and a <= t0 and b >= t1 and (b - a) / st <= render.MAX_TICKS


def _hit():
    return ss.search(ss.Session(), _hit.idx, Q, "data:x", ss.Options(top_k=1)).result.hits[0]


@pytest.fixture(autouse=True)
def _hit_index(idx):
    _hit.idx = idx


def linked_session(linked, **opts):
    return ss.search(ss.Session(), linked, Q, "data:image/jpeg;base64,QUERY", ss.Options(**opts), "data:image/jpeg;base64,THUMB")


def test_timeline_without_a_query():
    t = render.timeline(ss.Session())
    assert 'class="vs-timeline vs-tl-none"' in t and "No query yet" in t and 'data-action="goto-search"' in t


def test_timeline_suggestion_cards(linked):
    s = linked_session(linked, top_k=3)
    t = render.timeline(s, None, thumb_url)
    assert "vs-tl-list" in t and "Query 1" in t and 'src="data:image/jpeg;base64,THUMB"' in t
    assert "No sightings on the timeline yet · all scenarios" in t and "Back to timeline" not in t
    assert "Suggested timelines" in t and ">3 found<" in t and "Each suggestion links sightings" in t
    assert re.findall(r'<h3 class="vs-h3">(Suggestion [A-Z])</h3>', t) == ["Suggestion A", "Suggestion B", "Suggestion C"]
    assert t.count("Best match") == 1 and t.index("Best match") < t.index("Suggestion B")
    assert re.findall(r'class="vs-btn vs-btn-(\w+) vs-btn-block" data-action="use" data-id="(\d+)"', t) == [
        ("primary", "0"), ("secondary", "4"), ("secondary", "2")]  # groups by rank; the first button filled
    first = t[t.index("Suggestion A"):t.index("Suggestion B")]
    assert re.findall(r"<span>(c\d+)</span>", first) == ["c010", "c011", "c012"] and first.count('class="vs-arrow"') == 2
    stats = dict(re.findall(r"<dt>([^<]*)</dt><dd>([^<]*)</dd>", first))
    assert stats == {"Sightings": "3", "Cameras": "3", "Time span": "51 s", "Mean similarity": "0.78"}  # 10.0 .. 61.1 s
    assert "Or build the timeline yourself" in t and 'data-action="goto-search"' in t
    ss.set_options(s, linked, ss.Options(top_k=3, scenario="S05"))
    ss.confirm(s, IDS[0])
    ss.change(s)
    t = render.timeline(s, None, thumb_url)
    assert "1 confirmed sighting · scenario S05" in t and 'data-action="back"' in t and "Back to timeline" in t


def test_timeline_messages_when_nothing_is_suggested(linked, idx):
    s = linked_session(linked, top_k=3, scenario="S05", threshold=0.97)
    t = render.timeline(s, None, thumb_url)
    assert "Nothing to suggest at this threshold" in t and "matching threshold of 0.97" in t and "is-warning" in t
    assert 'data-action="goto-search"' in t and "vs-sugg" not in t
    s = linked_session(linked, top_k=3, scenario="S05", threshold=0.75)
    ss.reject(s, linked, IDS[0])
    ss.reject(s, linked, IDS[2])
    assert "No sighting of the selected scenario and cameras that is not rejected scores at or above" in render.timeline(s)
    ss.clear(s)
    t = render.timeline(s)
    assert "Search again to see suggested timelines" in t and 'data-action="goto-search"' in t
    t = render.timeline(ss.search(ss.Session(), idx, Q, "data:x", ss.Options(top_k=3)))
    assert "No suggested timelines for this index" in t and "no linking" in t


def filled(linked):
    s = linked_session(linked, top_k=10, scenario="S05", threshold=0.75)
    ss.use(s, 0)
    ss.confirm(s, IDS[2])
    return s


def test_timeline_summary_and_chart(linked):
    s = filled(linked)
    t = render.timeline(s, None, thumb_url)
    assert "vs-tl-timeline" in t and "Suggestion A · 3 sightings in 3 cameras · 1 confirmed, 2 suggested" in t
    stats = dict(re.findall(r"<dt>([^<]*)</dt><dd>([^<]*)</dd>", t[:t.index("Cross-camera timeline")]))
    assert stats == {"First seen": "00:00:10.0 · c010", "Last seen": "00:01:01.1 · c012", "Time span": "51 s"}
    assert 'data-action="change"' in t and "Change suggestion" in t
    assert 'data-action="play"' in t and "Play timeline" in t and "vs-player" not in t  # not played: no player
    assert "Sightings by camera, placed on synchronized time. Select a block to open the sighting." in t
    assert "Confirmed</span>" in t and "Suggested</span>" in t and "vs-swatch is-confirmed" in t
    assert 'data-axis="10:70:10"' in t and "is-compact" not in t
    assert re.findall(r'class="vs-tick" style="left:[\d.]+%">([^<]*)<', t) == [
        "00:00:10", "00:00:20", "00:00:30", "00:00:40", "00:00:50", "00:01:00"]  # the end of the axis is not labelled
    assert re.findall(r'class="vs-lane-label">Camera (c\d+)<', t) == ["c010", "c011", "c012"]  # by first sighting
    assert t.count('class="vs-grid"') == 3 * 5
    blocks = re.findall(r'<button type="button" class="vs-block is-(\w+)" data-action="open" data-id="([^"]+)" '
                        r'data-sid="[^"]+" style="([^"]+)"[^>]*>([^<]*)<', t)
    assert blocks == [("suggested", IDS[0], "left:0.000%;width:1.833%", "0.95"),
                      ("confirmed", IDS[2], "left:33.333%;width:1.833%", "0.80"),
                      ("suggested", IDS[5], "right:14.833%;width:1.833%", "0.60")]  # anchored on the nearer edge
    assert "min-width" in open(render.__file__.replace("render.py", "style.css")).read().split(".vs-block {")[1].split("}")[0]


def test_timeline_table_and_footnote(linked):
    s = filled(linked)
    t = render.timeline(s, None, thumb_url)
    table = t[t.index("Sightings in order"):]
    assert '<span class="vs-badge vs-badge-success">1 confirmed</span>' in table and ">2 suggested<" in table
    assert 'data-action="add"' in table and 'data-action="confirm-all"' in table
    heads = re.findall(r"<th>([^<]*)</th>", table)
    assert heads == ["#", "Sighting", "Start", "End", "Duration", "Since previous sighting", "Similarity", "Status"]
    rows = table.split("<tr ")[1:]  # the body rows (the head row is a plain <tr>)
    cells = [re.findall(r"<td>([^<]*)</td>", r) for r in rows]
    assert [c[:5] for c in cells] == [["00:00:10.0", "00:00:11.1", "1.1 s", "–", "0.95"],
                                      ["00:00:30.0", "00:00:31.1", "1.1 s", "+18.9 s", "0.80"],
                                      ["00:01:00.0", "00:01:01.1", "1.1 s", "+28.9 s", "0.60"]]
    assert re.findall(r'<td class="vs-num">(\d+)</td>', table) == ["1", "2", "3"]
    assert ">Suggested<" in rows[0] and 'data-action="confirm"' in rows[0] and 'data-action="reject"' in rows[0]
    assert ">Confirmed<" in rows[1] and 'data-action="confirm"' not in rows[1] and ">Remove<" in rows[1]
    assert f'data-action="open" data-id="{IDS[0]}"' in rows[0] and "Camera c010" in rows[0] and 'src="/file=' in rows[0]
    assert ("Sighting 3 scores 0.60 against the photo, below the matching threshold of 0.75. It is suggested because it "
            "matches the other sightings of this timeline.") in t
    ss.set_options(s, linked, ss.Options(top_k=10, scenario="S05"))  # no cut: no footnote
    assert "vs-tl-foot" not in render.timeline(s, None, thumb_url)
    ss.confirm_all(s)
    t = render.timeline(s, None, thumb_url)
    assert "3 confirmed" in t and "suggested</span>" not in t.split("Sightings in order")[1] and "confirm-all" not in t


def test_gap_is_measured_from_the_latest_end_of_the_earlier_sightings(linked):
    s = linked_session(linked, top_k=10)
    ss.use(s, 0)
    h = ss.timeline_rows(s)[0].hit
    spans = [("S05", 0, 100), ("S05", 10, 20), ("S05", 30, 40), ("S05", 105, 110), ("S06", 1, 2), ("S06", 4, 5)]
    rows = [ss.Row(replace(h, scenario=sc, sighting_id=f"{sc}_c010_{i:06d}", start_time=a, end_time=b), "suggested")
            for i, (sc, a, b) in enumerate(spans)]
    table = render.table(s, rows, thumb_url)
    gaps = [re.findall(r"<td>([^<]*)</td>", r)[3] for r in table.split("<tr ")[1:]]
    # C [30, 40] overlaps A [0, 100] although B [10, 20], the row above it, ended before; S06 starts its own count
    assert gaps == ["–", "overlaps", "overlaps", "+5.0 s", "–", "+2.0 s"]


def test_footnote_forms(linked):
    s = linked_session(linked, top_k=10, scenario="S05")
    ss.use(s, 0)
    rows = ss.timeline_rows(s)  # 0.95, 0.80, 0.60, all suggested
    assert render.footnote(rows, 0.0) == "" and render.footnote(rows, 0.5) == ""
    assert render.footnote(rows, 0.9) == ("Sightings 2 and 3 score 0.80 and 0.60 against the photo, below the matching "
                                          "threshold of 0.90. They are suggested because they match the other sightings "
                                          "of this timeline.")
    assert "Sightings 1, 2 and 3 score 0.95, 0.80 and 0.60" in render.footnote(rows, 0.99)
    more = rows + [ss.Row(replace(rows[2].hit, sighting_id=f"S05_c012_00010{i}", start_time=100 + i, end_time=101 + i,
                                  score=0.5 + i / 100), "suggested") for i in range(2)]
    assert render.footnote(more, 0.99).startswith("Sightings 1, 2, 3, 4 and 5 score 0.50 to 0.95 against the photo")
    assert "Sighting 3 scores 0.600 against the photo, below the matching threshold of 0.60" in render.footnote(rows, 0.6001)
    ss.confirm(s, IDS[5])
    assert render.footnote(ss.timeline_rows(s), 0.9).startswith("Sighting 2 scores 0.80")  # confirmed rows have no note


def test_timeline_of_confirmed_sightings_only(linked):
    s = linked_session(linked, top_k=3, scenario="S05")
    ss.confirm(s, IDS[0])
    ss.confirm(s, IDS[2])
    t = render.timeline(s, None, thumb_url)
    assert "Confirmed sightings · 2 sightings in 2 cameras · 2 confirmed" in t and "confirm-all" not in t
    assert ">2 confirmed<" in t and "suggested</span>" not in t and "vs-tl-foot" not in t
    ss.clear(s)  # the confirmed rows stay after a clear
    assert "Confirmed sightings · 2 sightings in 2 cameras" in render.timeline(s, None, thumb_url)


def test_timeline_opened_sighting(linked):
    s = filled(linked)
    ss.open_sighting(s, IDS[5])
    t = render.timeline(s, FRAMES, thumb_url)
    d = t[t.index('<section class="vs-panel vs-detail vs-tl-detail"'):t.index("Sightings in order")]
    assert t.index("Cross-camera timeline") < t.index("vs-tl-detail") < t.index("Sightings in order")  # between chart and table
    assert "Camera c012" in d and f"Sighting {IDS[5]}" in d and ">Suggested<" in d and "Similarity 0.60" in d
    facts = dict(re.findall(r"<dt>([^<]*)</dt><dd>([^<]*)</dd>", d))
    assert facts == {"Start": "00:01:00.0", "End": "00:01:01.1", "Duration": "1.1 s", "Frames": "601 – 612", "Scenario": "S05"}
    assert "Frame 106" in d and 'src="data:image/jpeg;base64,QUERY"' in d and "Sighting crop (largest box)" in d
    assert f'data-action="confirm" data-id="{IDS[5]}"' in d and f'data-action="reject" data-id="{IDS[5]}"' in d
    assert 'data-action="close"' in d
    assert t.count("is-selected") == 2  # the block and the row
    assert "Supporting frames are not available: no video" in render.timeline(s, "no video", thumb_url)
    ss.open_sighting(s, IDS[2])
    ss.clear(s)  # the confirmed sighting stays open; the query photo is gone
    d = render.timeline(s, None, thumb_url)
    assert "vs-tl-detail" in d and "Query photo</figcaption>" not in d and 'data-action="confirm"' not in d
    assert d.count('class="vs-ph"') == 3


def test_timeline_with_two_scenarios(linked):
    s = linked_session(linked, top_k=10)
    ss.confirm(s, IDS[0])
    ss.confirm(s, IDS[8])  # S02
    t = render.timeline(s, None, thumb_url)
    assert re.findall(r'class="vs-h3 vs-chart-scenario">Scenario (S\d+)<', t) == ["S02", "S05"]  # one chart per scenario
    assert t.count('class="vs-chart') == 2 and "each scenario has its own axis" in t
    assert "00:00:05.0 · S02 c006" in t and "several scenarios" in t
    cells = [re.findall(r"<td>([^<]*)</td>", r) for r in t.split("Sightings in order")[1].split("<tr ")[1:]]
    assert [c[3] for c in cells] == ["–", "–"]  # no time between sightings of two scenarios


def test_many_lanes_and_rows_are_compact(linked):
    s = linked_session(linked, top_k=10, scenario="S05")
    ss.use(s, 0)
    r = ss.timeline_rows(s)[0]
    rows = [ss.Row(replace(r.hit, camera=f"c{i:03d}", sighting_id=f"S05_c{i:03d}_000001", start_time=i, end_time=i + 2),
                   "suggested") for i in range(9)]
    c = render.chart(rows, None)
    assert "vs-chart is-compact" in c and c.count('class="vs-lane"') == 9
    assert "is-compact" not in render.chart(rows[:8], None)
    rows = [ss.Row(replace(r.hit, sighting_id=f"S05_c010_{i:06d}", start_time=i, end_time=i + 1), "suggested") for i in range(11)]
    assert 'class="vs-table is-compact"' in render.table(s, rows, thumb_url)
    assert 'class="vs-table"' in render.table(s, rows[:10], thumb_url)


def test_escaping(idx, linked):
    s = searched(idx, top_k=1)
    h = s.result.hits[0]
    h.camera = "<c&1>"
    assert "Camera &lt;c&amp;1&gt;" in render.card(h, thumb_url)
    s = linked_session(linked, top_k=3, scenario="S05")
    ss.use(s, 0)
    h = s.chosen.hits[0]
    h.camera, h.sighting_id = "<c&1>", 'S05_"x"_1'
    ss.open_sighting(s, h.sighting_id)
    t = render.timeline(s, None, thumb_url)
    assert "<c&1>" not in t and t.count("Camera &lt;c&amp;1&gt;") == 5  # lane, block (title, label), detail, table
    assert 'data-id="S05_&quot;x&quot;_1"' in t and 'S05_"x"' not in t
    sg = s.suggestions.suggestions[0]
    sg.camera_path[0] = "<b>"
    assert "&lt;b&gt;" in render.suggestion_card(sg) and "<b>" not in render.suggestion_card(sg)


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
    assert set(SHAPES) == {"search", "upload", "x", "chevron-down", "check", "car", "search-x", "play", "pause", "skip-back",
                           "skip-forward", "loader-circle", "circle-alert"}
    s = svg("check", 12, "c")
    assert s.startswith('<svg class="c"') and 'width="12"' in s and 'stroke="currentColor"' in s and SHAPES["check"] in s
    assert css_url("search").startswith('url("data:image/svg+xml,%3Csvg')


# ---- playback ----

def test_ordinal_place_and_gaps():
    assert [render.ordinal(i) for i in (1, 3, 10, 11, 12, 13, 21, 22, 23, 32, 111)] == [
        "first", "third", "tenth", "11th", "12th", "13th", "21st", "22nd", "23rd", "32nd", "111th"]
    assert render.place(3, 5) == "the third of five on this timeline" and render.place(1, 1) == "the only sighting on this timeline"
    assert render.place(13, 32) == "the 13th of 32 on this timeline" and render.cardinal(11) == "11"
    assert render.fmt_after(7.62) == "7.6 s" and render.fmt_after(72) == "1 min 12 s"


def test_timeline_play_button_and_preparing(linked):
    s = filled(linked)  # rows IDS[0] (suggested), IDS[2] (confirmed), IDS[5] (suggested)
    t = render.timeline(s, None, thumb_url)
    assert re.search(r'vs-btn-primary" data-action="play" data-id=""><svg[^>]*>.*?</svg>Play timeline</button>', t)
    ss.play(s)
    t = render.timeline(s, None, thumb_url, [("ready", 12, 12), ("preparing", 6, 12), ("waiting", 0, 12)])
    assert "vs-player-card is-preparing" in t and 'data-action="stop" data-id="">Cancel</button>' in t
    assert "Preparing the video</b><span>Sighting 2 of 3</span>" in t and ">Preparing 2 of 3<" in t
    assert re.findall(r'<span class="vs-badge vs-badge-(\w+)">(Ready|Preparing|Waiting|Failed)</span>', t) == [
        ("success", "Ready"), ("accent", "Preparing"), ("neutral", "Waiting")]
    assert re.findall(r"<b>Camera (c\d+)</b><span class=\"vs-muted\">([^<]*)</span>", t) == [
        ("c010", "00:00:10.0 – 00:00:11.1"), ("c011", "00:00:30.0 – 00:00:31.1"), ("c012", "00:01:00.0 – 00:01:01.1")]
    assert 'vs-progress-fill" style="width:50.0%"' in t and "First play of this timeline" in t
    assert t.count(" disabled>") == 4 and "vs-playhead" not in t and "<video" not in t  # controls, speed
    assert "Joining the clips" in render.timeline(s, None, thumb_url, [("ready", 12, 12)] * 3)
    assert ">Waiting<" in render.timeline(s, None, thumb_url)  # no progress yet
    ss.reject(s, linked, IDS[5])
    assert "The timeline changed" in render.timeline(s, None, thumb_url)
    ss.failed(s, s.playback.token, "Camera c010: <video> not found")
    t = render.timeline(s, None, thumb_url, [("failed", 3, 12), ("ready", 12, 12)])
    assert "The video cannot be prepared" in t and "Camera c010: &lt;video&gt; not found" in t and ">Failed<" in t
    assert 'data-action="stop" data-id="">Stop playing</button>' in t


def playing(s):
    rows = ss.timeline_rows(s)
    clips, t0 = [], 0.0
    for r in rows:
        clips.append(dict(sid=r.hit.sighting_id, scenario=r.hit.scenario, camera=r.hit.camera, start=t0, frames=12, fps=10.0,
                          time=r.hit.start_time))
        t0 += 1.2
    ss.prepared(s, s.playback.token, dict(url="/file=/videos/timeline-abc.mp4", key="timeline-abc", clips=clips))
    return clips


def test_timeline_playing(linked):
    s = filled(linked)
    ss.play(s)
    clips = playing(s)
    t = render.timeline(s, None, thumb_url)
    assert '<video class="vs-video" src="/file=/videos/timeline-abc.mp4" data-key="timeline-abc" muted playsinline' in t
    assert json.loads(html.unescape(re.search(r'data-clips="([^"]*)"', t)[1])) == clips  # the clip table for player.js
    assert 'data-action="stop" data-id="">Stop playing</button>' in t and ">Sighting 1 of 3<" in t and ">0.0 s / 1.1 s<" in t
    assert re.findall(r'class="vs-now( is-current)?" data-now="(\d)"', t) == [(" is-current", "0"), ("", "1"), ("", "2")]
    panels = re.split(r'<div class="vs-now[ "]', t)[1:]
    assert "Now playing · Camera c010" in panels[0] and "the first of three on this timeline" in panels[0]
    facts = dict(re.findall(r"<dt>([^<]*)</dt><dd>([^<]*)</dd>", panels[1]))
    assert facts == {"Synchronized time": "00:00:30.0 – 00:00:31.1", "Duration": "1.1 s", "Since previous": "+18.9 s",
                     "Similarity": "0.80"}
    assert "vs-badge-success\">Confirmed" in panels[1] and 'data-action="confirm"' not in panels[1]  # Remove only
    assert 'data-action="confirm" data-id="S05_c010_000001"' in panels[0] and 'data-action="reject"' in panels[0]
    assert re.findall(r'class="vs-next-when">([^<]*)<', panels[0]) == ["starts 18.9 s after this sighting ends",
                                                                       "starts 28.9 s after sighting 2 ends"]
    assert "This is the last sighting of the timeline." in panels[2]
    assert re.findall(r'<option value="([\d.]+)"( selected)?>', t) == [("0.5", ""), ("1", " selected"), ("2", ""), ("4", "")]
    assert '<div class="vs-playhead" hidden><span class="vs-playhead-time"></span></div>' in t and 'data-scenario="S05"' in t
    assert "Select a block to play the sighting." in t and t.count(" disabled>") == 0
    s.playback.video["clips"] = clips[:2]  # not the video of these rows: shown as being prepared
    assert "vs-player-card is-preparing" in render.timeline(s, None, thumb_url)


def test_up_next_overlaps_and_other_scenarios(linked):
    s = filled(linked)
    rows = ss.timeline_rows(s)
    rows[1] = replace(rows[1], hit=replace(rows[1].hit, start_time=11.0))  # starts before sighting 1 ends
    rows[2] = replace(rows[2], hit=replace(rows[2].hit, scenario="S06"))
    assert re.findall(r'class="vs-next-when">([^<]*)<', render.up_next(rows, 0)) == ["overlaps this sighting",
                                                                                     "in scenario S06"]


def test_timeline_label_of_an_example_query(linked):
    s = ss.pick(ss.Session(), linked, "s05_c010_1", "c010", Q, "data:image/jpeg;base64,QUERY", ss.Options(scenario="S05"),
                "data:image/jpeg;base64,THUMB")
    t = render.timeline(s, None, thumb_url)
    assert '<p class="vs-strong">Example · c010</p>' in t and "Query 1" not in t  # the query card of state A
    ss.use(s, s.suggestions.suggestions[0].group)
    assert '<p class="vs-strong">Example · c010</p>' in render.timeline(s, None, thumb_url)  # the summary of state B
    ss.search(s, linked, Q, "data:image/jpeg;base64,PHOTO", s.options)  # the first photo of the user is Query 1
    assert '<p class="vs-strong">Query 1</p>' in render.timeline(s, None, thumb_url)
