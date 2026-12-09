"""Drive a running demo in headless Chromium (Playwright): the three states of the Search tab, the Timeline tab, the
interactions, and screenshots at 1440 px for the comparison with the design. Prints one line per check and exits with 1
if one fails.

  uv run python ui_check.py --photo <vehicle photo> [--url http://127.0.0.1:7860] [--out cache/screenshots]
                            [--timeline-threshold 0.65]
  (once: uv run playwright install chromium)

Search steps: empty state; upload (the crop tool opens) and confirm the crop; search (10 candidates, or all sightings at
or above the index's threshold if fewer reach it; the slider starts at that threshold); select the second candidate;
confirm it; reject the third; Timeline tab with the confirmed sighting; camera filter, cameras removed with Backspace;
threshold raised until "Not found"; out-of-range and empty slider boxes; clear; a second upload and clear; an option
change and a clear made while a search runs; the results in dark mode.
Example steps (a new page; with an index of S05, which the examples are cut from): the gallery with six tiles; each
example picked in turn fills the photo without a crop step, marks its tile, lists candidates with its own camera first,
and the Timeline tab offers a suggested timeline for it; an upload after a pick and Clear drop the selection; the empty
state and a picked example in dark mode.
Timeline steps (a new page; the index of the demo needs a linking): before a search; Go to Search; the suggested
timelines after a search (at --timeline-threshold if given); Use this timeline; Confirm on a row; Remove on a row (also
off the Search list); a threshold above a suggested sighting (rows kept, footnote); a block opens the sighting; Change
suggestion and Back to timeline; Confirm all; Add sighting and a candidate confirmed on the Search tab; Confirm match and
Reject on the Search tab shown on the timeline; the timeline in dark mode.
Playback steps (a new page; Suggestion A of the photo): Play timeline and the preparing state (timed in the page from
the click); the video plays (its time advances, the playhead and the label move, block and row of the sighting on
screen marked); next and previous sighting; the speed (playbackRate); a block and a row jump to their sighting; Confirm
during playback (the same video goes on); Remove of the sighting on screen (the next one plays, no clip encoded again);
Stop; Play again (the kept video, timed); Stop; the preparing state of the last suggestion and Cancel; the player in
dark mode. The times are printed with the checks; a cold run needs a demo that has not prepared these videos yet.
"""
import argparse
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

RESULTS = "#vs-results"
TL = "#vs-timeline"
OK = []


def check(name, cond, info=""):
    OK.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}{f'  ({info})' if info else ''}")


def detail_id(pg):
    return pg.get_attribute(f"{RESULTS} .vs-detail", "data-id")


def card_ids(pg):
    return pg.eval_on_selector_all(f"{RESULTS} .vs-list-scroll button.vs-card", "cs => cs.map(c => c.dataset.id)")


def card_cameras(pg):
    return pg.eval_on_selector_all(f"{RESULTS} .vs-card .vs-card-title", "ts => ts.map(t => t.firstChild.textContent.trim())")


def wait(pg, js, arg=None, timeout=20000):
    pg.wait_for_function(js, arg=arg, timeout=timeout)
    time.sleep(0.3)


def slider_box(pg, label):
    return pg.locator(".vs-slider", has_text=label).locator("input[type=number]")


def set_slider(pg, label, value):
    box = slider_box(pg, label)
    box.fill(str(value))
    box.press("Enter")


def card_count(pg, n):
    return f"() => document.querySelectorAll('{RESULTS} .vs-list-scroll button.vs-card').length === {n}"


def above_threshold(pg):
    """Number of sightings at or above the threshold from the list's badge ("N above threshold"); None without a cut."""
    badge = pg.inner_text(f"{RESULTS} .vs-list-head .vs-badge")
    return int(badge.split()[0].replace(",", "")) if "above threshold" in badge else None


def cleared(pg):
    return pg.evaluate(f"() => !!(document.querySelector('{RESULTS} .vs-empty') && document.querySelector('.vs-editor .empty')"
                       " && document.querySelector('.vs-photo-caption.is-empty'))")


def panel_state(pg):
    """What a failed check of a clear reports: the results, the editor and the line under the photo."""
    return pg.evaluate(f"""() => `results ${{document.querySelector('{RESULTS} .vs-empty') ? 'empty' : 'shown'}}, editor `
        + `${{document.querySelector('.vs-editor .empty') ? 'empty' : 'with a photo'}}, line under the photo `
        + `'${{document.querySelector('.vs-photo-caption')?.innerText.replace(/\\s+/g, ' ').trim()}}'`""")


def search(pg, photo):
    pg.set_input_files(".vs-editor input[type=file]", photo)
    pg.wait_for_selector(".vs-editor button:has-text('Confirm crop')", timeout=15000)
    check("upload opens the crop tool", True)
    pg.click(".vs-editor button:has-text('Confirm crop')")
    wait(pg, "() => !document.querySelector('.vs-photo-caption.is-empty')")
    t = time.time()
    pg.click(".vs-search-btn")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-results')", timeout=60000)
    return time.time() - t


def shoot(pg, a, name):
    pg.mouse.move(1430, 890)  # no hover state in the screenshots
    time.sleep(0.3)
    pg.screenshot(path=os.path.join(a.out, name), full_page=True)


def run(pg, a):
    def shot(name):
        shoot(pg, a, name)

    pg.goto(a.url + "/?__theme=light")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    check("empty state with three steps", pg.locator(".vs-steps li").count() == 3)
    shot("search_1_empty.png")

    dt = search(pg, a.photo)
    ids = card_ids(pg)
    n = above_threshold(pg)  # the slider starts at the index's threshold: fewer than 10 sightings may reach it
    want = 10 if n is None else min(10, n)
    check("search lists candidates", len(ids) == want and len(ids) >= 3,
          f"{len(ids)} cards of {'all' if n is None else f'{n} above the threshold'}, {dt:.1f} s incl. frames")
    check("best candidate selected with three supporting frames", detail_id(pg) == ids[0]
          and pg.locator(f"{RESULTS} .vs-frames img").count() == 3)
    shot("search_2_results.png")

    pg.click(f"{RESULTS} .vs-card[data-id='{ids[1]}']")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-detail')?.dataset.id === '{ids[1]}'")
    check("select opens the second candidate", card_ids(pg) == ids, "list unchanged")
    pg.click(f"{RESULTS} .vs-detail [data-action=confirm]")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-card.is-confirmed')")
    check("confirm marks the card", pg.get_attribute(f"{RESULTS} .vs-card.is-confirmed", "data-id") == ids[1])
    pg.click(f"{RESULTS} .vs-card[data-id='{ids[2]}']")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-detail')?.dataset.id === '{ids[2]}'")
    pg.click(f"{RESULTS} .vs-detail [data-action=reject]")
    wait(pg, f"() => !document.querySelector('{RESULTS} .vs-card[data-id=\"{ids[2]}\"]')")
    after = card_ids(pg)
    check("reject takes the card out and the next one moves up", ids[2] not in after and len(after) == (10 if n is None else min(10, n - 1))
          and after[:2] == ids[:2] and detail_id(pg) == after[2], pg.inner_text(f"{RESULTS} .vs-foot"))

    pg.click("button[role=tab]:has-text('Timeline')")
    time.sleep(0.5)
    check("Timeline tab shows the confirmed sighting", tl_rows(pg) == [[ids[1], "confirmed"]]
          and pg.inner_text(f"{TL} .vs-tl-summary .vs-small").startswith("Confirmed sightings · 1 sighting"))
    pg.click("button[role=tab]:has-text('Search')")

    cams = pg.locator(".vs-cameras input")
    check("Scenario and Cameras accept choices only (no typing)",
          pg.locator(".vs-dropdown input").evaluate_all("l => l.length === 2 && l.every(e => e.readOnly)"))
    for c in a.cameras:
        cams.click()  # the dropdowns accept choices only: pick from the list
        pg.locator("[role=listbox] [role=option]").filter(has_text=re.compile(rf"(^|\s){re.escape(c)}\s*$")).click()
        time.sleep(0.8)
    pg.keyboard.press("Escape")
    wait(pg, "(cs) => { const t = [...document.querySelectorAll('#vs-results .vs-card .vs-card-title')]"
             ".map(e => e.firstChild.textContent.trim().slice(7)); return t.length && t.every(c => cs.includes(c)); }", a.cameras)
    check("camera filter keeps only the chosen cameras", True, ", ".join(card_cameras(pg)))
    cams.click()
    cams.press("Backspace")  # Gradio fires change, not input, for this
    pg.keyboard.press("Escape")
    wait(pg, "(c) => { const t = [...document.querySelectorAll('#vs-results .vs-card .vs-card-title')]"
             ".map(e => e.firstChild.textContent.trim().slice(7)); return t.length && t.every(x => x === c); }", a.cameras[0])
    check("Backspace removes a camera and re-ranks", True, ", ".join(sorted(set(card_cameras(pg)))))
    cams.click()
    cams.press("Backspace")
    pg.keyboard.press("Escape")
    wait(pg, "(c) => [...document.querySelectorAll('#vs-results .vs-card .vs-card-title')]"
             ".some(e => e.firstChild.textContent.trim().slice(7) !== c)", a.cameras[0])
    check("Backspace on the last camera restores All cameras", pg.inner_text(".vs-cameras .token") == "All cameras",
          ", ".join(sorted(set(card_cameras(pg)))))

    set_slider(pg, "Matching threshold", 0.5)
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-badge-accent')?.textContent.includes('above threshold')")
    check("threshold cuts the list", True, pg.inner_text(f"{RESULTS} .vs-list-head .vs-badge"))
    set_slider(pg, "Matching threshold", 0.99)
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-state-not-found')")
    check("Not found with gauge and three closest sightings", pg.locator(f"{RESULTS} .vs-gauge").count() == 1
          and pg.locator(f"{RESULTS} .vs-closest .vs-card").count() == 3,
          pg.inner_text(f"{RESULTS} .vs-banner-body p >> nth=0"))
    shot("search_3_not_found.png")

    set_slider(pg, "Matching threshold", 2)
    wait(pg, "() => [...document.querySelectorAll('.vs-slider input[type=number]')].some(b => b.value === '1')")
    check("threshold 2 is applied as 1 and shown as 1", slider_box(pg, "Matching threshold").input_value() == "1"
          and pg.locator(f"{RESULTS} .vs-state-not-found").count() == 1)
    set_slider(pg, "Matching threshold", 0)
    set_slider(pg, "Number of results", 100)
    wait(pg, card_count(pg, 50))
    check("100 results are applied as 50 and shown as 50", slider_box(pg, "Number of results").input_value() == "50")
    set_slider(pg, "Number of results", "")
    time.sleep(1.5)
    check("an emptied box gets the applied value back", slider_box(pg, "Number of results").input_value() == "50"
          and len(card_ids(pg)) == 50)
    set_slider(pg, "Number of results", 10)
    wait(pg, card_count(pg, 10))
    check("later events work after the out-of-range input", True)

    pg.click(".vs-clear-btn")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-empty') && document.querySelector('.vs-editor .empty')")
    check("clear removes the photo and the results", cleared(pg))
    pg.click("button[role=tab]:has-text('Timeline')")
    check("confirmed sightings survive the clear", [ids[1], "confirmed"] in tl_rows(pg))
    pg.click("button[role=tab]:has-text('Search')")

    search(pg, a.photo)  # second cycle: Gradio 6.33 clears the editor once only if it is given None
    pg.click(".vs-clear-btn")
    time.sleep(2)
    check("a second clear removes the photo again", cleared(pg))
    pg.click(".vs-search-btn")
    time.sleep(2)
    warned = "Upload a photo of the vehicle first" in pg.inner_text("body")
    check("Search after the clear warns and does not search", warned and cleared(pg), f"warning shown: {warned}; {panel_state(pg)}")

    search(pg, a.photo)  # races: events made while a search runs are applied after it, in order
    pg.click(".vs-search-btn")
    set_slider(pg, "Number of results", 3)
    time.sleep(3)
    check("Number of results changed during a search is applied after it", len(card_ids(pg)) == 3
          and slider_box(pg, "Number of results").input_value() == "3", f"{len(card_ids(pg))} cards")
    pg.click(".vs-search-btn")
    pg.click(".vs-clear-btn")
    time.sleep(3)
    check("Clear during a search stays cleared", cleared(pg), panel_state(pg))

    pg.goto(a.url + "/?__theme=dark")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    search(pg, a.photo)
    check("dark mode applies the .dark tokens", pg.evaluate(
        "() => getComputedStyle(document.querySelector('.vs-detail')).backgroundColor") == "rgb(31, 35, 40)")
    shot("search_2_results_dark.png")


EX = "#vs-examples"


def picked(pg):
    """The id of the selected example tile, or None."""
    return pg.evaluate(f"() => document.querySelector('{EX} .vs-example.is-selected')?.dataset.id ?? null")


def pick(pg, i):
    """Pick the i-th example and wait until its search is shown -> (id, camera, seconds from the click)."""
    t = pg.locator(f"{EX} .vs-example").nth(i)
    eid, cam = t.get_attribute("data-id"), t.inner_text().strip()
    t0 = time.time()
    t.click()
    wait(pg, "([cam, id]) => document.querySelector('.vs-photo-caption')?.textContent.includes('Example · camera ' + cam) && "
             f"document.querySelector('{EX} .vs-example.is-selected')?.dataset.id === id && "
             f"document.querySelector('{RESULTS} .vs-results') && !document.querySelector('.vs-editor .empty')",
         [cam, eid], timeout=60000)  # the results first, then the photo in the editor (a second event)
    return eid, cam, time.time() - t0


def run_examples(pg, a, shot):
    """The example photos under the query photo, on a new page (a new session)."""
    pg.goto(a.url + "/?__theme=light")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    if "S05" not in pg.inner_text(".vs-facts-row"):
        print("      (the index holds no S05: the examples are not offered and their steps are not run)")
        return
    tiles = pg.eval_on_selector_all(f"{EX} .vs-example", "ts => ts.map(t => [t.dataset.id, t.innerText.trim(), "
                                    "t.querySelector('img').naturalWidth])")
    check("the gallery shows six examples under the photo, with the empty state's text for them", len(tiles) == 6
          and all(w > 0 for *_, w in tiles) and "Or try an example" in pg.inner_text(EX) and picked(pg) is None
          and pg.inner_text(f"{RESULTS} .vs-empty h2") == "Upload a photo or pick an example"
          and pg.inner_text(f"{RESULTS} .vs-steps li >> nth=0").endswith("Upload a photo of the vehicle, or pick an example"),
          ", ".join(c for _, c, _ in tiles))
    shot("search_1_empty_examples.png")

    own, suggested = [], []
    for i in range(len(tiles)):
        eid, cam, dt = pick(pg, i)
        time.sleep(1.5)  # the editor opens its crop tool once the photo has loaded; the page confirms it at once
        cams = card_cameras(pg)
        why = [x for x, bad in (("tile", picked(pg) != eid), ("no photo", pg.locator(".vs-editor .empty").count()),
                                ("crop open", pg.locator(".vs-editor button:has-text('Confirm crop')").count()),
                                ("help", f"so its own sighting in {cam} ranks first" not in pg.inner_text(".vs-photo-panel")))
               if bad]
        own.append((not why, cams[:1] == [f"Camera {cam}"], len(cams), dt, why))
        if i == 3:
            shot("search_5_example_chosen.png")
        tab(pg, "Timeline")
        wait(pg, f"() => document.querySelector('{TL} .vs-sugg, {TL} .vs-tl-notice')")
        suggested.append((cam, pg.locator(f"{TL} .vs-sugg").count(), pg.inner_text(f"{TL} .vs-tl-query .vs-strong")))
        tab(pg, "Search")
    check("picking an example fills the photo without a crop step, marks its tile and lists candidates",
          all(o[0] and o[2] >= 1 for o in own), "; ".join(f"{c}: {o[2]} cards, {o[3]:.1f} s{' ' + str(o[4]) if o[4] else ''}"
                                                          for (c, *_), o in zip(suggested, own)))
    check("its own camera ranks first", all(o[1] for o in own))
    check("the Timeline tab offers a suggested timeline for each example", all(n >= 1 and q == f"Example · {c}"
                                                                               for c, n, q in suggested),
          ", ".join(f"{c}: {n}" for c, n, _ in suggested))

    pg.dispatch_event(".vs-editor", "pointerdown")  # the user's click on the photo area, which set_input_files leaves out
    pg.set_input_files(".vs-editor input[type=file]", a.photo)
    pg.wait_for_selector(".vs-editor button:has-text('Confirm crop')", timeout=15000)
    wait(pg, "() => document.querySelector('.vs-photo-caption')?.textContent.includes('Photo to search')")
    check("an upload after a pick drops the selection", picked(pg) is None
          and "Crop the photo closely" in pg.inner_text(".vs-photo-panel"), " ".join(pg.inner_text(".vs-photo-caption").split()))
    pg.click(".vs-editor button:has-text('Confirm crop')")
    time.sleep(0.5)

    pick(pg, 1)
    pg.click(".vs-clear-btn")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-empty') && document.querySelector('.vs-editor .empty')")
    check("Clear drops the selection", cleared(pg) and picked(pg) is None and "Crop the photo closely" in pg.inner_text(".vs-photo-panel"))

    pg.goto(a.url + "/?__theme=dark")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    shot("search_1_empty_examples_dark.png")
    pick(pg, 3)
    time.sleep(0.5)
    css = pg.evaluate(f"""() => [getComputedStyle(document.querySelector('.vs-photo-panel')).backgroundColor,
        getComputedStyle(document.querySelector('{EX} .vs-example.is-selected img')).borderTopColor,
        getComputedStyle(document.querySelector('{EX} .vs-example.is-selected span')).color,
        getComputedStyle(document.querySelector('{EX} .vs-example:not(.is-selected) img')).borderTopColor]""")
    check("the gallery in dark mode applies the .dark tokens", css == ["rgb(31, 35, 40)", "rgb(249, 115, 22)",
                                                                    "rgb(249, 115, 22)", "rgb(61, 68, 77)"], ", ".join(css))
    shot("search_5_example_chosen_dark.png")


def tab(pg, name):
    pg.click(f"button[role=tab]:has-text('{name}')")
    time.sleep(0.5)


def selected_tab(pg):
    return pg.inner_text("button[role=tab].selected").strip()


def tl_rows(pg):
    """[sighting id, status] of the rows of the timeline's table, in order."""
    return pg.eval_on_selector_all(f"{TL} tr[data-sid]", "rs => rs.map(r => [r.dataset.sid, "
                                   "r.classList.contains('is-confirmed') ? 'confirmed' : 'suggested'])")


def tl_click(pg, sel):
    pg.click(f"{TL} {sel}")


def row_is(pg, sid, status):
    return f"() => document.querySelector('{TL} tr[data-sid=\"{sid}\"]')?.classList.contains('is-{status}')"


def summary(pg):
    return pg.inner_text(f"{TL} .vs-tl-summary .vs-small")


def run_timeline(pg, a, shot):
    """The Timeline tab on a new page (a new session)."""
    pg.goto(a.url + "/?__theme=light")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    tab(pg, "Timeline")
    check("Timeline before a search asks for a query", pg.locator(f"{TL} .vs-tl-none [data-action=goto-search]").count() == 1)
    tl_click(pg, "[data-action=goto-search]")
    wait(pg, "() => document.querySelector('button[role=tab].selected')?.textContent.includes('Search')")
    check("Go to Search switches to the Search tab", selected_tab(pg) == "Search")
    search(pg, a.photo)
    if a.timeline_threshold is not None:
        set_slider(pg, "Matching threshold", a.timeline_threshold)
        time.sleep(1.5)
    tab(pg, "Timeline")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg')")
    paths = pg.eval_on_selector_all(f"{TL} .vs-sugg .vs-path", "ps => ps.map(p => p.textContent)")
    cards = len(paths)
    check("suggested timelines shown, the first marked Best match", 1 <= cards <= 3
          and pg.inner_text(f"{TL} .vs-tl-suggestions .vs-badge") == f"{cards} found"
          and pg.inner_text(f"{TL} .vs-sugg.is-best .vs-badge") == "Best match"
          and pg.locator(f"{TL} .vs-sugg .vs-btn-primary").count() == 1, f"{cards}: " + " | ".join(paths))
    shot("timeline_1_suggestions.png")
    n = int(pg.inner_text(f"{TL} .vs-sugg.is-best .vs-stats dd >> nth=0"))
    tl_click(pg, ".vs-sugg.is-best [data-action=use]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
    rows = tl_rows(pg)
    check("Use this timeline fills the chart and the table", len(rows) == n and {s for _, s in rows} == {"suggested"}
          and pg.locator(f"{TL} .vs-block.is-suggested").count() == n and summary(pg).startswith("Suggestion A · "),
          f"{summary(pg)}; {pg.locator(f'{TL} .vs-lane').count()} lanes")

    first = rows[0][0]
    tl_click(pg, f"tr[data-sid='{first}'] [data-action=confirm]")
    wait(pg, row_is(pg, first, "confirmed"))
    check("Confirm on a row confirms the sighting", pg.locator(f"{TL} .vs-block.is-confirmed[data-sid='{first}']").count() == 1
          and pg.locator(f"{TL} .vs-table-head .vs-badge-success").inner_text() == "1 confirmed")

    listed = card_ids(pg)
    gone = next((s for s, _ in rows[1:] if s in listed), rows[-1][0])
    tl_click(pg, f"tr[data-sid='{gone}'] [data-action=reject]")
    wait(pg, f"() => !document.querySelector('{TL} tr[data-sid=\"{gone}\"]')")
    tab(pg, "Search")
    foot = pg.inner_text(f"{RESULTS} .vs-foot")
    check("Remove takes the row off the timeline and the sighting off the Search list",
          len(tl_rows(pg)) == n - 1 and gone not in card_ids(pg) and "1 rejected" in foot, f"was listed: {gone in listed}; {foot}")

    rows = tl_rows(pg)
    low = min(pg.eval_on_selector_all(f"{TL} .vs-block.is-suggested", "bs => bs.map(b => parseFloat(b.textContent))"))
    t, before = round(low + 0.01, 2), slider_box(pg, "Matching threshold").input_value()
    set_slider(pg, "Matching threshold", t)
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-foot')")
    tab(pg, "Timeline")
    note = pg.inner_text(f"{TL} .vs-tl-foot")
    check("a higher threshold keeps the chosen rows and notes the suggested sightings below it", tl_rows(pg) == rows
          and f"below the matching threshold of {t:.2f}" in note, note)
    shot("timeline_2_filled.png")
    tab(pg, "Search")
    set_slider(pg, "Matching threshold", before)  # back to the threshold in force before this step
    time.sleep(1.5)
    tab(pg, "Timeline")

    sid = pg.get_attribute(f"{TL} .vs-block >> nth=0", "data-sid")
    tl_click(pg, ".vs-block >> nth=0")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-detail')?.dataset.id === '{sid}' && "
             f"document.querySelectorAll('{TL} .vs-tl-detail .vs-frames img').length === 3")
    check("selecting a block opens the sighting with its supporting frames",
          pg.locator(f"{TL} .vs-block.is-selected[data-sid='{sid}']").count() == 1
          and pg.locator(f"{TL} tr.is-selected[data-sid='{sid}']").count() == 1
          and pg.locator(f"{TL} .vs-tl-detail .vs-compare img").count() == 2, pg.inner_text(f"{TL} .vs-tl-detail .vs-title"))
    shot("timeline_3_opened.png")
    tl_click(pg, "[data-action=close]")
    wait(pg, f"() => !document.querySelector('{TL} .vs-tl-detail')")

    confirmed = [s for s, st in tl_rows(pg) if st == "confirmed"]
    tl_click(pg, ".vs-tl-summary [data-action=change]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-list')")
    card = pg.inner_text(f"{TL} .vs-tl-query .vs-small")
    has_back = pg.locator(f"{TL} .vs-tl-query [data-action=back]").count() == 1
    tl_click(pg, ".vs-tl-query [data-action=back]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
    check("Change suggestion keeps the confirmed sightings; Back to timeline shows them", has_back
          and card.startswith(f"{len(confirmed)} confirmed sighting") and tl_rows(pg) == [[s, "confirmed"] for s in confirmed]
          and summary(pg).startswith("Confirmed sightings"), card)

    tl_click(pg, ".vs-tl-summary [data-action=change]")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg.is-best')")
    tl_click(pg, ".vs-sugg.is-best [data-action=use]")
    wait(pg, f"() => document.querySelector('{TL} [data-action=confirm-all]')")
    tl_click(pg, "[data-action=confirm-all]")
    wait(pg, f"() => !document.querySelector('{TL} [data-action=confirm-all]')")
    rows = tl_rows(pg)
    check("Confirm all confirms every suggested row", rows and {s for _, s in rows} == {"confirmed"}, f"{len(rows)} confirmed")

    tl_click(pg, "[data-action=add]")
    wait(pg, "() => document.querySelector('button[role=tab].selected')?.textContent.includes('Search')")
    on = {s for s, _ in rows}
    if not [c for c in card_ids(pg) if c not in on]:  # every listed candidate is on the timeline: list more
        set_slider(pg, "Matching threshold", 0)
        wait(pg, card_count(pg, 10))
    new = [c for c in card_ids(pg) if c not in on]
    pg.click(f"{RESULTS} .vs-card[data-id='{new[0]}']")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-detail')?.dataset.id === '{new[0]}'")
    pg.click(f"{RESULTS} .vs-detail [data-action=confirm]")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-card.is-confirmed[data-id=\"{new[0]}\"]')")
    tab(pg, "Timeline")
    check("Add sighting opens the Search tab; a candidate confirmed there is on the timeline as Confirmed",
          [new[0], "confirmed"] in tl_rows(pg) and len(tl_rows(pg)) == len(rows) + 1, new[0])

    tab(pg, "Search")
    pg.click(f"{RESULTS} .vs-card[data-id='{new[1]}']")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-detail')?.dataset.id === '{new[1]}'")
    pg.click(f"{RESULTS} .vs-detail [data-action=confirm]")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-card.is-confirmed[data-id=\"{new[1]}\"]')")
    pg.click(f"{RESULTS} .vs-card[data-id='{new[0]}']")
    wait(pg, f"() => document.querySelector('{RESULTS} .vs-detail')?.dataset.id === '{new[0]}'")
    pg.click(f"{RESULTS} .vs-detail [data-action=reject]")
    wait(pg, f"() => !document.querySelector('{RESULTS} .vs-card[data-id=\"{new[0]}\"]')")
    tab(pg, "Timeline")
    rows = tl_rows(pg)
    check("Confirm match and Reject on the Search tab show on the timeline at once",
          [new[1], "confirmed"] in rows and new[0] not in {s for s, _ in rows}, f"{len(rows)} rows")

    pg.goto(a.url + "/?__theme=dark")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    search(pg, a.photo)
    if a.timeline_threshold is not None:
        set_slider(pg, "Matching threshold", a.timeline_threshold)
        time.sleep(1.5)
    tab(pg, "Timeline")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg.is-best')")
    tl_click(pg, ".vs-sugg.is-best [data-action=use]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
    first = tl_rows(pg)[0][0]
    tl_click(pg, f"tr[data-sid='{first}'] [data-action=confirm]")
    wait(pg, row_is(pg, first, "confirmed"))
    css = pg.evaluate(f"""() => [getComputedStyle(document.querySelector('{TL} .vs-chart-card')).backgroundColor,
        getComputedStyle(document.querySelector('{TL} .vs-block.is-confirmed')).backgroundColor,
        getComputedStyle(document.querySelector('{TL} .vs-lane-track')).backgroundColor]""")
    check("Timeline in dark mode applies the .dark tokens", css == ["rgb(31, 35, 40)", "rgb(249, 115, 22)", "rgb(42, 48, 55)"],
          ", ".join(css))
    shot("timeline_2_filled_dark.png")


PLAYER = f"{TL} .vs-player-card"
VIDEO = f"{TL} video.vs-video"


def player_state(pg):
    """What the player shows: the sighting on screen (from the clip table and the time of the video), its position text,
    the playhead and the marked block and row."""
    return pg.evaluate(f"""() => {{
        const p = document.querySelector('{TL} .vs-player[data-clips]'), v = p && p.querySelector('video');
        if (!v) return null;
        const clips = JSON.parse(p.dataset.clips), t = v.currentTime;
        let k = 0; clips.forEach((c, i) => {{ if (c.start <= t + 1e-3) k = i; }});
        const h = document.querySelector('{TL} .vs-playhead:not([hidden])');
        return {{k, n: clips.length, sid: clips[k].sid, t, paused: v.paused, rate: v.playbackRate, ready: v.readyState,
                 error: v.error && v.error.code, key: v.dataset.key, start: clips[k].start, clips: clips.map(c => c.sid),
                 pos: p.querySelector('.vs-player-pos').textContent, label: p.querySelector('.vs-screen-time').textContent,
                 head: h ? [h.getBoundingClientRect().left, h.textContent] : null,
                 block: [...document.querySelectorAll('{TL} .vs-block.is-playing')].map(b => b.dataset.sid),
                 row: [...document.querySelectorAll('{TL} tr.is-playing')].map(r => r.dataset.sid),
                 now: [...document.querySelectorAll('{TL} .vs-now.is-current')].map(e => Number(e.dataset.now))}};
    }}""")


def timed_click(pg, sel):
    """Click `sel` inside the page and record there, in ms from the click: when the player appears (card), every
    render of the preparing state (prep: the first, with its text and its number of sightings; statuses: all seen),
    when a new video element appears (video) and when it starts playing (playing)."""
    pg.evaluate(f"""(sel) => {{
        const root = document.querySelector('{TL}'), t0 = performance.now(), m = window.vsMarks = {{statuses: []}};
        const at = () => Math.round(performance.now() - t0), old = root.querySelector('video.vs-video');
        if (window.vsObs) window.vsObs.disconnect();
        window.vsObs = new MutationObserver(() => {{
            const c = root.querySelector('.vs-player-card');
            if (c && m.card === undefined) m.card = at();
            if (c && c.classList.contains('is-preparing')) {{
                if (m.prep === undefined) Object.assign(m, {{prep: at(), text: c.querySelector('.vs-screen').innerText,
                                                             items: c.querySelectorAll('.vs-prep-list li').length}});
                c.querySelectorAll('.vs-prep-list .vs-badge').forEach((b) => {{
                    if (!m.statuses.includes(b.textContent)) m.statuses.push(b.textContent); }});
            }}
            const v = root.querySelector('video.vs-video');
            if (v && v !== old && m.video === undefined) {{
                m.video = at();
                v.addEventListener('playing', () => {{ if (m.playing === undefined) m.playing = at(); }}, {{once: true}});
            }}
        }});
        window.vsObs.observe(root, {{subtree: true, childList: true, attributes: true, characterData: true}});
        document.querySelector(sel).click();
    }}""", sel)


def marks(pg, timeout=120):
    """The marks of timed_click once the new video plays (or after `timeout` s): times in s."""
    pg.wait_for_function("() => window.vsMarks.playing !== undefined", timeout=timeout * 1000)
    m = pg.evaluate("() => window.vsMarks")
    return {k: v / 1000 if k in ("card", "prep", "video", "playing") else v for k, v in m.items()}


def run_playback(pg, a, shot):
    """Playback of Suggestion A on a new page (a new session)."""
    pg.goto(a.url + "/?__theme=light")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    search(pg, a.photo)
    if a.timeline_threshold is not None:
        set_slider(pg, "Matching threshold", a.timeline_threshold)
        time.sleep(1.5)
    tab(pg, "Timeline")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg.is-best')")
    tl_click(pg, ".vs-sugg.is-best [data-action=use]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
    rows = [s for s, _ in tl_rows(pg)]
    timed_click(pg, f"{TL} .vs-tl-summary [data-action=play]")
    m = marks(pg)
    check("Play timeline shows the preparing state", "prep" in m and "Preparing the video" in m["text"]
          and re.search(r"Sighting \d+ of \d+", m["text"]) and m["items"] == len(rows),
          f"after {m['prep']:.2f} s: {m['text']!r}; statuses seen: {', '.join(m['statuses'])}" if "prep" in m else
          "not shown: the video was kept already (restart the demo for a cold run)")
    st = player_state(pg)
    check("the video of the timeline is prepared and plays", st["n"] == len(rows) and st["clips"] == rows and st["error"] is None
          and st["ready"] >= 2, f"video after {m['video']:.2f} s, playing after {m['playing']:.2f} s; {st['n']} sightings")
    size, dur = pg.evaluate(f"""async () => {{ const v = document.querySelector('{VIDEO}');
        return [(await (await fetch(v.src)).blob()).size, v.duration]; }}""")
    print(f"      video of the timeline: {size / 1e6:.2f} MB, {dur:.1f} s")

    a0, h0 = player_state(pg), None
    time.sleep(1.5)
    a1 = player_state(pg)
    check("the time advances and the playhead, the label and the marks follow it",
          a1["t"] > a0["t"] + 0.8 and a1["head"] and a0["head"] and a1["head"][0] > a0["head"][0] and a1["label"] != a0["label"]
          and a1["block"] == [a1["sid"]] and a1["row"] == [a1["sid"]] and a1["now"] == [a1["k"]]
          and a1["pos"] == f"Sighting {a1['k'] + 1} of {a1['n']}" and a1["head"][1] == a1["label"],
          f"t {a0['t']:.1f} -> {a1['t']:.1f} s; playhead x {a0['head'][0]:.0f} -> {a1['head'][0]:.0f} px, {a1['label']}")

    pg.click(f"{TL} [data-player=next]")
    time.sleep(0.4)
    n1 = player_state(pg)
    pg.click(f"{TL} [data-player=prev]")
    time.sleep(0.4)
    p1 = player_state(pg)
    check("next and previous step between the sightings", n1["k"] == a1["k"] + 1 and n1["t"] - n1["start"] < 0.6
          and n1["pos"] == f"Sighting {n1['k'] + 1} of {n1['n']}" and p1["k"] == a1["k"] and p1["t"] - p1["start"] < 0.6,
          f"{a1['k'] + 1} -> {n1['k'] + 1} -> {p1['k'] + 1}")

    pg.select_option(f"{TL} .vs-speed", "2")
    b0, w0 = player_state(pg), time.time()
    time.sleep(1.5)
    b1, w1 = player_state(pg), time.time()
    rate = (b1["t"] - b0["t"]) / (w1 - w0)
    pg.select_option(f"{TL} .vs-speed", "1")
    check("the speed sets the playback rate in the browser", b0["rate"] == 2 and 1.5 < rate < 2.5 and b1["key"] == b0["key"]
          and player_state(pg)["rate"] == 1, f"2x: {rate:.2f} s of video per s, same video")

    k = min(3, len(rows) - 1)
    pg.click(f"{TL} .vs-block[data-sid='{rows[k]}']")
    time.sleep(0.4)
    j1 = player_state(pg)
    pg.click(f"{TL} tr[data-sid='{rows[1]}'] .vs-row-open")
    time.sleep(0.4)
    j2 = player_state(pg)
    check("a block and a row jump to their sighting (without opening it)", j1["k"] == k and j2["k"] == 1
          and pg.locator(f"{TL} .vs-tl-detail").count() == 0, f"block -> sighting {j1['k'] + 1}, row -> sighting {j2['k'] + 1}")

    k = min(2, len(rows) - 1)  # the sighting on screen for Confirm and Remove
    pg.click(f"{TL} .vs-block[data-sid='{rows[k]}']")
    time.sleep(1.2)
    pg.evaluate(f"() => {{ document.querySelector('{VIDEO}').vsMark = 1; }}")
    c0 = player_state(pg)
    tl_click(pg, ".vs-now.is-current [data-action=confirm]")
    wait(pg, row_is(pg, rows[k], "confirmed"))
    c1 = player_state(pg)
    same = pg.evaluate(f"() => document.querySelector('{VIDEO}').vsMark === 1")
    check("Confirm during playback confirms the sighting on screen; the same video goes on", same and c1["key"] == c0["key"]
          and c1["t"] >= c0["t"] and not c1["paused"] and c0["sid"] == rows[k]
          and pg.inner_text(f"{TL} .vs-now.is-current .vs-badge-success") == "Confirmed", f"{c0['sid']} at {c0['t']:.1f} -> {c1['t']:.1f} s")
    shot("timeline_4_playing.png")

    r0 = player_state(pg)
    timed_click(pg, f"{TL} .vs-now.is-current [data-action=reject]")
    m = marks(pg)
    r1 = player_state(pg)
    check("Remove during playback takes the sighting off; the next one plays, from the kept clips",
          r1["key"] != r0["key"] and r1["clips"] == rows[:k] + rows[k + 1:] and r1["k"] == k and r1["sid"] == rows[k + 1]
          and set(m["statuses"]) <= {"Ready"} and pg.locator(f"{TL} tr[data-sid='{rows[k]}']").count() == 0,
          f"{r0['sid']} removed, {r1['sid']} plays after {m['playing']:.2f} s; statuses seen: {', '.join(m['statuses']) or 'none'}")
    rows = r1["clips"]

    tl_click(pg, ".vs-tl-summary [data-action=stop]")
    wait(pg, f"() => !document.querySelector('{PLAYER}')")
    check("Stop playing closes the player", pg.locator(f"{TL} .vs-tl-summary [data-action=play]").count() == 1
          and pg.locator(f"{TL} .vs-playhead").count() == 0 and pg.locator(f"{TL} .is-playing").count() == 0)
    timed_click(pg, f"{TL} .vs-tl-summary [data-action=play]")
    m = marks(pg)
    st = player_state(pg)
    check("Play again starts the kept video without preparing it", "prep" not in m and st["clips"] == rows and st["k"] == 0,
          f"video after {m['video']:.2f} s, playing after {m['playing']:.2f} s")
    tl_click(pg, ".vs-tl-summary [data-action=stop]")
    wait(pg, f"() => !document.querySelector('{PLAYER}')")

    # the preparing state on the last suggestion (not prepared yet): its screenshot, then Cancel
    tl_click(pg, ".vs-tl-summary [data-action=change]")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg')")
    if pg.locator(f"{TL} .vs-sugg").count() > 1:
        tl_click(pg, ".vs-sugg:last-child [data-action=use]")
        wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
        timed_click(pg, f"{TL} .vs-tl-summary [data-action=play]")
        pg.wait_for_selector(f"{PLAYER}.is-preparing", timeout=20000)
        # read before the screenshot: on an idle machine the preparation can end while the page is captured
        text, cancel = pg.inner_text(f"{TL} .vs-screen"), pg.inner_text(f"{TL} .vs-tl-summary [data-action=stop]")
        shot("timeline_3_preparing.png")
        tl_click(pg, ".vs-tl-summary [data-action=stop]")
        wait(pg, f"() => !document.querySelector('{PLAYER}')")
        time.sleep(1)
        players, plays = pg.locator(PLAYER).count(), pg.locator(f"{TL} .vs-tl-summary [data-action=play]").count()
        check("Cancel during the preparation closes the player", cancel == "Cancel" and players == 0 and plays == 1,
              f"{' '.join(text.split())}; button {cancel!r}, then {players} player, {plays} Play timeline")
    else:
        print("      (one suggestion only: the preparing screenshot and Cancel are not checked)")

    pg.goto(a.url + "/?__theme=dark")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    search(pg, a.photo)
    if a.timeline_threshold is not None:
        set_slider(pg, "Matching threshold", a.timeline_threshold)
        time.sleep(1.5)
    tab(pg, "Timeline")
    wait(pg, f"() => document.querySelector('{TL} .vs-sugg.is-best')")
    tl_click(pg, ".vs-sugg.is-best [data-action=use]")
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-timeline')")
    timed_click(pg, f"{TL} .vs-tl-summary [data-action=play]")
    marks(pg)
    pg.click(f"{TL} .vs-block >> nth=2")
    time.sleep(2.5)
    css = pg.evaluate(f"""() => [getComputedStyle(document.querySelector('{PLAYER}')).backgroundColor,
        getComputedStyle(document.querySelector('{TL} .vs-playhead')).backgroundColor,
        getComputedStyle(document.querySelector('{TL} .vs-screen-label')).backgroundColor]""")
    check("the player in dark mode applies the .dark tokens", css == ["rgb(31, 35, 40)", "rgb(249, 115, 22)", "rgb(31, 35, 40)"], ", ".join(css))
    shot("timeline_4_playing_dark.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--photo", required=True, help="photo of one vehicle")
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default="cache/screenshots", help="directory of the screenshots")
    ap.add_argument("--cameras", nargs="+", default=["c018", "c020"], help="cameras for the filter step")
    ap.add_argument("--timeline-threshold", type=float, default=None,
                    help="matching threshold for the Timeline and playback steps (default: the index's threshold)")
    ap.add_argument("--playback-only", action="store_true", help="run the playback steps only")
    ap.add_argument("--examples-only", action="store_true", help="run the example steps only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        external = []
        pg.on("request", lambda r: external.append(r.url) if not r.url.startswith((a.url, "data:", "blob:")) else None)
        try:
            if a.examples_only:
                run_examples(pg, a, lambda name: shoot(pg, a, name))
            else:
                if not a.playback_only:
                    run(pg, a)
                    run_examples(pg, a, lambda name: shoot(pg, a, name))
                    run_timeline(pg, a, lambda name: shoot(pg, a, name))
                run_playback(pg, a, lambda name: shoot(pg, a, name))
        finally:
            check("no request leaves the app", not external, ", ".join(external[:3]))
            b.close()
    print(f"{sum(OK)} of {len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
