"""Drive a running demo in headless Chromium (Playwright): the three states of the Search tab, the interactions, and
screenshots at 1440 px for the comparison with the design. Prints one line per check and exits with 1 if one fails.

  uv run python ui_check.py --photo <vehicle photo> [--url http://127.0.0.1:7860] [--out cache/screenshots]
  (once: uv run playwright install chromium)

Steps: empty state; upload (the crop tool opens) and confirm the crop; search (10 candidates, or all sightings at or
above the index's threshold if fewer reach it; the slider starts at that threshold); select the second candidate; confirm it;
reject the third; Timeline tab; camera filter, cameras removed with Backspace; threshold raised until "Not found";
out-of-range and empty slider boxes; clear; a second upload and clear; an option change and a clear made while a search
runs; the results in dark mode.
"""
import argparse
import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

RESULTS = "#vs-results"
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


def run(pg, a):
    def shot(name):
        pg.mouse.move(1430, 890)  # no hover state in the screenshots
        time.sleep(0.3)
        pg.screenshot(path=os.path.join(a.out, name), full_page=True)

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
    tl = pg.inner_text(".vs-timeline")
    check("Timeline tab lists the confirmed sighting", "1 confirmed sighting" in tl and ids[1] in tl)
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
    check("confirmed sightings survive the clear", ids[1] in pg.inner_text(".vs-timeline"))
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--photo", required=True, help="photo of one vehicle")
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default="cache/screenshots", help="directory of the screenshots")
    ap.add_argument("--cameras", nargs="+", default=["c018", "c020"], help="cameras for the filter step")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        external = []
        pg.on("request", lambda r: external.append(r.url) if not r.url.startswith((a.url, "data:", "blob:")) else None)
        try:
            run(pg, a)
        finally:
            check("no request leaves the app", not external, ", ".join(external[:3]))
            b.close()
    print(f"{sum(OK)} of {len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
