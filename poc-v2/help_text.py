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
- a **tracklet index**: one entry per vehicle track in one camera ({len(eng.meta)} tracklets), and
- a **vehicle index**: tracklets of different cameras grouped into the same vehicle ({len(eng.clusters)} multi-camera vehicles).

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
- **Top K:** how many sightings and vehicle candidates are listed.
- **'Not found' threshold:** if the best sighting score is below this value, the demo reports **Not found**. The default
  ({threshold}) was tuned on the validation scenario S02 (best F1). Lower it to see weaker candidates; raise it to be stricter.
- **Search:** runs the query. The line above the tabs then shows the outcome.
"""),
        ("Reading the result line", """
- `N candidate sightings (best score s ≥ threshold t)`: N sightings in the top-K list score above the threshold.
- `⚠️ Not found: best score s < threshold t`: nothing passed the threshold; the lists are still shown, for reference only.
- `Query camera cXXX is excluded`: reminder that the query's own camera is not searched.
- `Ground-truth check` (dataset picks only): how many of the other cameras the vehicle really passed are covered by the
  top-K sightings, and the rank of the first vehicle candidate whose sightings are mostly this vehicle.

**Score** everywhere is the cosine similarity between Re-ID embeddings (1 = identical appearance). On the S05 demo index,
sightings of the same vehicle score 0.57–0.82 (median 0.67) and other vehicles that still reach the top 10 score
0.49–0.67 (median 0.57). The ranges overlap, mostly for vehicles of the same model and colour, so compare candidates
and check frames instead of trusting one number.
"""),
        ("Tab 1 · Sightings (tracklets)", """
One row / thumbnail per **sighting** = one continuous track of a vehicle in one camera, ranked by score.

| Column | Meaning |
|---|---|
| Rank | position in the list (used by tabs 3 and 4) |
| Camera | camera id |
| Time (s) | first – last synchronized time the vehicle was tracked in that camera |
| Score | similarity to the query |
| Above threshold | yes / no |
| Track | tracker id inside that camera |
| Correct (GT) | ✓ same vehicle as the query, ✗ different vehicle (dataset picks only) |

The thumbnail is the crop with the largest box of that track; the caption repeats rank, camera, start time and score.
"""),
        ("Tab 2 · Vehicle candidates (routes)", """
One row per **vehicle candidate**: tracklets from different cameras that were grouped offline as the same vehicle
(appearance + camera-pair travel time + no overlap within a camera). A candidate with `Cameras = 1` is a single tracklet
that was not grouped (or a group whose other sightings were in the excluded query camera). Each candidate is a **route**.

| Column | Meaning |
|---|---|
| Score | similarity between the query and the average embedding of the candidate's sightings (several viewpoints) |
| Cameras / Sightings | number of distinct cameras / tracklets in the candidate |
| Route | `camera@start time` in time order |
| Correct (GT) | how many of its sightings are the query vehicle, e.g. `3/3` |

**Vehicle candidate rank:** choosing a rank draws that route in the **timeline** and **map** below immediately.
This view usually covers more cameras than tab 1, but a wrongly merged candidate brings wrong sightings with it.
"""),
        ("Tab 3 · Confirm → re-rank by travel time", f"""
Use this after you have checked a sighting (e.g. with tab 4) and believe it is the right vehicle.

1. **Rank of the sighting you confirm:** a rank from tab 1. **Confirm → re-rank** keeps the score order but moves
   sightings that are impossible given the travel time between camera pairs (learned from training-scenario ground truth)
   to the end. {'' if prior else '(This index has no travel-time prior, so the order does not change.)'}
2. The table shows the new order. **Travel time** = `confirmed` (your sighting), `consistent` or `inconsistent` with it.
3. **Sightings on the timeline:** the demo proposes the confirmed sighting plus, for every other camera, the best
   time-consistent sighting above the threshold. Tick / untick entries and press **Redraw timeline**.

The timeline and map below then show this confirmed timeline.
"""),
        ("Tab 4 · Supporting frames", """
**Sighting rank** (from tab 1) → **Show frames** shows three original video frames of that sighting with the vehicle's
box in green: the first frame, the frame with the largest box (or the middle one) and the last frame. The caption gives
camera, frame number and synchronized time; the line above repeats track id, frame range, score and the ground-truth
vehicle id when known. Use it to verify a sighting before confirming it in tab 3.
"""),
        ("Reading the timeline", """
Shared by tab 2 (route of a vehicle candidate) and tab 3 (confirmed timeline); it shows whichever was used last.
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
        ("Limits and tips", f"""
- The 'Not found' threshold was tuned on ground-truth tracklets. On the S05 demo index (19 cameras × 1000 frames) about
  **15%** of dataset queries get 'Not found' although the vehicle is there, and about **68%** of the sightings above the
  threshold are correct. Treat
  the threshold as a confidence hint and always look at the lists.
- Uploaded photos that differ a lot from CCTV (phone photos, other angles) were not evaluated.
- One photo shows one side of the vehicle; the hardest case is a front view against cameras that only see the rear.
  The vehicle candidates in tab 2 help because they average several viewpoints.
- The travel-time prior exists only for scenarios with training ground truth (S02, S05).
- Typical workflow: **Search → tab 1 → check a sighting in tab 4 → confirm it in tab 3 → read the timeline and map**,
  or **tab 2 → pick a vehicle candidate** to see a whole route at once.
"""),
    ]


def full_reference(step_list):
    return "\n\n---\n\n".join(f"### {i + 1}. {t}\n{md.strip()}" for i, (t, md) in enumerate(step_list))
