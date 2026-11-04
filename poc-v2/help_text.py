"""Help / tutorial texts of the Gradio demo (English, as the UI). steps() returns (title, markdown) pairs."""


def steps(eng, threshold, example_label):
    cfg = eng.cfg
    prior = eng.prior is not None
    example = (f"Press **Load example query** below: it selects *{example_label}* in the dataset picker. Then press **Search**."
               if example_label else "This index has no ground truth, so upload a photo of a vehicle.")
    return [
        ("What this demo does", f"""
Given **one photo of a vehicle**, the demo finds **where and when** that vehicle appears in the indexed CCTV cameras.

**Offline (already done, `build_index.py`):** every camera video was processed once:
detection (**{cfg['detector']}**) → single-camera tracking (**{cfg['tracker']}**) → filtering of short, parked and
out-of-ROI tracks → 5 crops per track → vehicle Re-ID embedding (**{cfg['reid']}**). The result is
- a **sighting index**: one entry per **sighting** = one continuous track of a vehicle in one camera ({len(eng.meta)} sightings), and
- a **route index**: sightings in different cameras grouped offline as the same vehicle ({len(eng.clusters)} multi-camera routes).

**Online (this page):** your photo is embedded with the same Re-ID model and compared with both indexes.
A search takes about a second (mostly the web round trip); no video is re-processed.

The header line shows what was indexed: scenario, number of cameras × frames per camera, models, and whether the
camera-pair travel-time prior is available ({'on' if prior else 'off'} for this index).
"""),
        ("Choose a query", f"""
Two ways (left column):
- **Query photo (upload):** drag a vehicle photo or crop in. Its camera is unknown, so nothing is excluded and no
  ground truth is shown.
- **...or pick a vehicle from the dataset:** each entry is a ground-truth vehicle that appears in at least two indexed
  cameras, e.g. `Vehicle 420 · query c024 (frame 558) · 8 other indexed cameras`. The demo crops that vehicle from the
  camera and frame where it looks largest and puts the crop into the photo box. Because the true identity is known,
  results are marked ✓ / ✗.

{example}
"""),
        ("Search settings", f"""
- **Exclude the camera that took the query:** for dataset picks, the camera the query crop came from is removed from the
  results; otherwise the query would trivially find itself. Has no effect on uploaded photos.
- **Score threshold:** only sightings and route candidates scoring at least this value are listed. If no sighting
  reaches it, the demo reports **Not found**. The default ({threshold}) was tuned on the validation scenario S02 (best
  F1). Lower it and search again to see weaker candidates; raise it to be stricter.
- **Search:** runs the query. The line above the tabs then shows the outcome.
"""),
        ("Reading the result line", """
- `N sightings and M route candidates at or above the threshold t (best score s)`: the sizes of the lists in tabs 1 and 2.
- `⚠️ Not found: best sighting score s < threshold t`: no sighting reached the threshold, so tab 1 is empty (a route
  candidate can still reach it; the line then says so).
- `Query camera cXXX is excluded`: reminder that the query's own camera is not searched.
- `Ground-truth check` (dataset picks only): how many of the other cameras the vehicle really passed are covered by the
  listed sightings, and the first route candidate whose sightings are mostly this vehicle.

**Sighting numbers (#):** every sighting gets a number, its position in the score ranking of this search (#1 = best).
The number stays the same in every tab, including after re-ranking in tab 3, so `#3` always means the same sighting.
Route candidates are numbered separately (`Route 1`, `Route 2`, …).

**Score** everywhere is the cosine similarity between Re-ID embeddings (1 = identical appearance). On the S05 demo index,
sightings of the same vehicle score 0.57–0.82 (median 0.67) and other vehicles that still reach the top 10 score
0.49–0.67 (median 0.57). The ranges overlap, mostly for vehicles of the same model and colour, so compare candidates
and check frames instead of trusting one number.
"""),
        ("Tab 1 · Sightings", """
One row per **sighting** = one continuous track of a vehicle in one camera, ranked by score. Only sightings scoring
at least the threshold are listed.

| Column | Meaning |
|---|---|
| # | sighting number (= rank in this search; the same in every tab) |
| Camera | camera id |
| Time (s) | first – last synchronized time the vehicle was tracked in that camera |
| Score | similarity to the query |
| Correct (GT) | ✓ same vehicle as the query, ✗ different vehicle (dataset picks only) |

**Frames of a sighting:** click a table row. Three original video frames appear below the table with the vehicle's
box in green: the first frame, the frame with the largest box (or the middle
one) and the last frame. The caption gives camera, frame number and synchronized time; the line above repeats the
frame range, score and the ground-truth vehicle id when known. Use it to verify a sighting before confirming it in tab 3.
"""),
        ("Tab 2 · Route candidates", """
One row per **route candidate**: sightings in different cameras that were grouped offline as the same vehicle
(appearance + camera-pair travel time + no overlap within a camera). A route with `Cameras = 1` is a single sighting
that was not grouped (or a group whose other sightings were in the excluded query camera). Only routes scoring at least
the threshold are listed; a route can still contain sightings below the threshold, which are then not in tab 1.

| Column | Meaning |
|---|---|
| Route | route number (separate from the sighting numbers) |
| Score | similarity between the query and the average embedding of the route's sightings (several viewpoints) |
| Cameras / Sightings | number of distinct cameras / sightings in the route |
| Path | `camera@start time (#)` in time order; `#` is the sighting number (its frames: tab 1, if listed there) |
| Correct (GT) | how many of its sightings are the query vehicle, e.g. `3/3` |

**Route candidate:** choosing one draws that route in the **timeline** and **map** below immediately.
This view usually covers more cameras than tab 1, but a wrongly merged route brings wrong sightings with it.
"""),
        ("Tab 3 · Confirm a sighting", f"""
Use this after you have checked a sighting (its frames in tab 1) and believe it is the right vehicle.

1. **Sighting # you confirm** → **Confirm**. The demo keeps the score order but moves sightings that are impossible
   given the travel time between camera pairs (learned from training-scenario ground truth{
   ', in either direction of travel' if eng.time_mode == 'either' else ', in the direction seen in training'}) to the end.
   {'' if prior else '(This index has no travel-time prior, so the order does not change.)'}
2. The table shows the sightings of tab 1 in the new order; every row keeps its **#**. **Travel time** = `confirmed`
   (your sighting), `consistent` or `inconsistent` with it. **Click a row** to see that sighting's three frames (box in
   green) right below the table, the same view as in tab 1, so you can check it without leaving tab 3.
3. **Sightings on the timeline:** the demo proposes the confirmed sighting plus, for every other camera, the best
   time-consistent sighting above the threshold. Tick / untick entries and press **Redraw timeline**.

The timeline and map below then show this confirmed timeline.
"""),
        ("Reading the timeline", """
Shared by tab 2 (a route candidate) and tab 3 (confirmed timeline); it shows whichever was used last.
**Click the image** (or its ⛶ button) to view it full screen; click again or press Esc to return.

- **x axis:** synchronized time in seconds (all cameras on one clock, from the dataset's camera offsets).
- **y axis:** the cameras that appear in the plotted sightings, sorted by name (not by position).
- **One bar = one sighting:** left end = first time the vehicle was tracked in that camera, right end = last time.
- **Colour:** green ✓ / red ✗ by ground truth (dataset picks), blue = unknown (uploaded photo).
  A **thick black outline** marks the sighting you confirmed. The **number** next to a bar is its score.
- **Dashed line:** joins the bar centres in order of start time, i.e. the path through the cameras.

How to judge it:
- The **gap between bars** is the travel time between two cameras.
- **Overlapping bars** in different cameras are normal for cameras watching the same intersection (e.g. c020 and c021),
  but suspicious for cameras far apart: a vehicle cannot be in two distant places at once.
- A consistent route looks like one staircase; an isolated bar far from the others is usually a wrong sighting.
"""),
        ("Reading the map", """
**Click the image** (or its ⛶ button) to view it full screen; click again or press Esc to return.

- **Grey dots:** the road area each indexed camera looks at (ROI centre projected to GPS with the dataset calibration),
  in metres east / north of the cameras' centre. They are not the mounting positions, and there is no street map.
- **Numbered circles:** cameras of the plotted sightings in time order (1 = earliest; colour goes from purple to yellow),
  the same order as the timeline. **Orange arrows** go from one sighting to the next.
- **Left panel:** all cameras; the **red rectangle** is the area of the **right panel**, a zoom on the route (its width is
  in the panel title). Cameras of one intersection are only 10–50 m apart, so check them in the zoom.

**Sanity check with both plots:** distance on the map ÷ gap on the timeline = speed. Example: vehicle 420 goes
c018 (0–5 s) → … → c027 (90–100 s), about 1 km in about 90 s, i.e. ~40 km/h, which is plausible in town. Jumps of
hundreds of metres within a few seconds, or arrows going back and forth, point to a wrong sighting.
"""),
        ("Route video", """
**▶ Make a video of the route shown above** cuts the original video of every sighting of the route that the timeline
and map currently show (a route candidate from tab 2, or the confirmed timeline of tab 3) and plays the clips one after
another in time order.

- **Header, first line:** which sighting the clip shows (its number #, as in the tabs), its position in the route
  (e.g. `3/6`), the camera and the synchronized time of the frame.
- **Header, second line:** score, ground-truth mark, `confirmed` for the sighting you confirmed in tab 3, and
  `(not tracked)` on context frames. The clips follow each other directly, in time order.
- **Green box:** our tracker's box of that sighting in every frame (not ground truth). When the vehicle is small, a
  **zoom** inset shows the boxed area enlarged, in the corner away from the vehicle. One second before and after the
  tracked span is included for context; there the box is missing.
- **Playback speed:** 0.5x, 1x (default, real time), 2x or 4x. It only changes how fast the browser plays the video,
  also while it is playing; the video itself always has every frame. Building takes a few seconds (about 4 s for a
  route of 6 sightings); a route that was already built plays at once.
- The video belongs to the route shown at the time; it is cleared when you pick another route or redraw the timeline.
"""),
        ("Limits and tips", f"""
- The 'Not found' threshold was tuned on sightings built from ground-truth boxes (S02). On the S05 demo index (19 cameras × 1000 frames) about
  **15%** of dataset queries get 'Not found' although the vehicle is there, and about **68%** of the sightings above the
  threshold are correct. Treat
  the threshold as a confidence hint and always look at the lists.
- Uploaded photos that differ a lot from CCTV (phone photos, other angles) were not evaluated.
- One photo shows one side of the vehicle; the hardest case is a front view against cameras that only see the rear.
  The route candidates in tab 2 help because they average several viewpoints.
- The travel-time prior exists only for scenarios with training ground truth (S02, S05).
- Typical workflow: **Search → tab 1 → click a sighting to check its frames → confirm it in tab 3 → read the timeline
  and map → make the route video**, or **tab 2 → pick a route candidate** to see a whole route at once.
"""),
    ]


def full_reference(step_list):
    return "\n\n---\n\n".join(f"### {i + 1}. {t}\n{md.strip()}" for i, (t, md) in enumerate(step_list))
