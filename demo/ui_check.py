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
Timeline steps (a new page; the index of the demo needs a linking): before a search; Go to Search; the suggested
timelines after a search (at --timeline-threshold if given); Use this timeline; Confirm on a row; Remove on a row (also
off the Search list); a threshold above a suggested sighting (rows kept, footnote); a block opens the sighting; Change
suggestion and Back to timeline; Confirm all; Add sighting and a candidate confirmed on the Search tab; Confirm match and
Reject on the Search tab shown on the timeline; the timeline in dark mode.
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
    check("Search after the clear warns and does not search",
          "Upload a photo of the vehicle first" in pg.inner_text("body") and cleared(pg))

    search(pg, a.photo)  # races: events made while a search runs are applied after it, in order
    pg.click(".vs-search-btn")
    set_slider(pg, "Number of results", 3)
    time.sleep(3)
    check("Number of results changed during a search is applied after it", len(card_ids(pg)) == 3
          and slider_box(pg, "Number of results").input_value() == "3", f"{len(card_ids(pg))} cards")
    pg.click(".vs-search-btn")
    pg.click(".vs-clear-btn")
    time.sleep(3)
    check("Clear during a search stays cleared", cleared(pg))

    pg.goto(a.url + "/?__theme=dark")
    pg.wait_for_selector(f"{RESULTS} .vs-empty")
    time.sleep(1)
    search(pg, a.photo)
    check("dark mode applies the .dark tokens", pg.evaluate(
        "() => getComputedStyle(document.querySelector('.vs-detail')).backgroundColor") == "rgb(31, 35, 40)")
    shot("search_2_results_dark.png")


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
    t = round(low + 0.01, 2)
    set_slider(pg, "Matching threshold", t)
    wait(pg, f"() => document.querySelector('{TL} .vs-tl-foot')")
    tab(pg, "Timeline")
    note = pg.inner_text(f"{TL} .vs-tl-foot")
    check("a higher threshold keeps the chosen rows and notes the suggested sightings below it", tl_rows(pg) == rows
          and f"below the matching threshold of {t:.2f}" in note, note)
    shot("timeline_2_filled.png")
    if a.timeline_threshold is not None:
        tab(pg, "Search")
        set_slider(pg, "Matching threshold", a.timeline_threshold)
        wait(pg, f"() => !document.querySelector('{TL} .vs-tl-foot')")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--photo", required=True, help="photo of one vehicle")
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default="cache/screenshots", help="directory of the screenshots")
    ap.add_argument("--cameras", nargs="+", default=["c018", "c020"], help="cameras for the filter step")
    ap.add_argument("--timeline-threshold", type=float, default=None,
                    help="matching threshold for the Timeline steps (default: the index's threshold)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        external = []
        pg.on("request", lambda r: external.append(r.url) if not r.url.startswith((a.url, "data:", "blob:")) else None)
        try:
            run(pg, a)
            run_timeline(pg, a, lambda name: shoot(pg, a, name))
        finally:
            check("no request leaves the app", not external, ", ".join(external[:3]))
            b.close()
    print(f"{sum(OK)} of {len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
