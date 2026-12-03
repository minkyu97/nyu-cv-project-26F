# Vehicle search demo

`demo/` is the user interface of the vehicle search system, built with Gradio. The user uploads one photo of a vehicle, crops it to the vehicle, and receives the **sightings** of the index ranked by similarity: each with its camera, synchronized time span, supporting frames and a crop to compare with the photo, or **"Not found"** when no sighting reaches the matching threshold. A sighting is one tracklet of a vehicle in one camera (`vehicle_search/README.md`, Section 4). On the Timeline tab, the user picks one of the **suggested timelines** of the query, or confirms sightings one by one, and sees the sightings of the vehicle by camera on synchronized time.

The demo reads an index built by `vehicle_search` and uses its search API (`vehicle_search.search`, Section 7 of its README) for every embedding, score and ranking, and its suggestions (`vehicle_search.suggest`, Section 8) for every suggested timeline; it adds the screen, the session state of a user, and the rendering of the results. The similarity shown is the score of the index's matching method (`manifest["matching"]`): cosine similarity, or, for an index built with cross-camera DBA, the cosine similarity with the augmented sighting embeddings.

| Tab | Content |
|---|---|
| Search | Complete: query photo with a crop step, search options, candidate list, sighting detail, "Not found" |
| Timeline | Complete except playback: suggested timelines of the query, the chosen or confirmed timeline on synchronized time by camera, the sightings in order with confirm and remove, the opened sighting |

---

## 1. Starting the demo

The directory is a uv project (Python 3.12, Gradio 6.33.0) that depends on `vehicle_search` by path (editable), with the same CUDA 12.8 builds of torch on Linux and Windows.

```bash
cd demo
uv sync
uv run python app.py --index ../vehicle_search/cache/indexes/s05_default
uv run python app.py --index ../vehicle_search/cache/indexes/s05_finetuned --checkpoint <fine-tuned checkpoint>.pt
```

The screen is served at `http://127.0.0.1:7860`.

The final index of the system is the S05 index of `experiments/matching_threshold`: YOLO26x, NMS at IoU 0.40, BoT-SORT, the fine-tuned SigLIP2-B 384 embedder, cross-camera DBA as the matching method and the threshold 0.74 (its README, Sections 7.1 and 7.5). It carries the linking selected in `experiments/timeline_linking` (average linkage at 0.70 with the time gate `max_gap` of 60 s and the group score `max`; 810 groups), which the suggested timelines need. It is built outside the repository and passed with `--index` and `--checkpoint` like any other index. An index without a linking works as well; the Timeline tab then offers no suggestions and shows the confirmed sightings only.

| Option | Meaning |
|---|---|
| `--index` | Index directory built by `vehicle_search.build_index` (required) |
| `--checkpoint` | Checkpoint of the fine-tuned embedder; required for an index built with `finetuned` and checked by SHA-256 against its manifest; ignored (with a note) for other indexes |
| `--dataset` | CityFlowV2 root (`AICity22_Track1_MTMC_Tracking`) from which the supporting frames are decoded; default: the repository's `dataset/` |
| `--device` | Device of the embedder: `auto` (default: CUDA when available), `cuda` or `cpu` |
| `--host`, `--port` | Address and port of the server (default `127.0.0.1` and `7860`) |

- **Errors at start:** a missing index directory, checkpoint file or dataset directory and a fine-tuned index without `--checkpoint` (the message names the checkpoint file and its SHA-256 prefix from the manifest) stop the program with a message that names the option. An index that cannot be used stops it with "--index: unusable index at ...": an index that `vehicle_search` rejects, or a manifest that the screen cannot show (no scenario names, a camera entry without scenario or camera name, a threshold outside [0, 1]). A checkpoint of another model or a file that is no checkpoint stops it with "cannot load the embedder of the index: ..." and the reason. A dataset missing at its default place is reported as a note; the search then works and the detail says that the supporting frames are not available.
- **Start-up time:** loading the index and the model takes about 10 s (Section 6).
- **Network:** the server binds to the local address only and is never shared through a public link. The page loads nothing from the network: fonts come from the system (Inter first in the font stack), the icons are embedded SVG, and the analytics of Gradio are switched off.
- **Device:** on the CPU a search takes about a quarter of a second (Section 6), so `--device cpu` is sufficient for the demo and leaves the GPU free.

---

## 2. The screen

The layout, spacing, type and colours follow the design of the Search tab (three states at 1440 px, light and dark mode) and of the Timeline tab (before and after a suggestion is chosen). The header shows the name, the tagline and the facts of the loaded index read from its manifest: scenarios, number of cameras, number of sightings and the Re-ID model (for example "SigLIP2-B 384, fine-tuned").

### 2.1 Query panel

The query panel stays on the left in every state.

- **Query photo with the crop step.** The search does not detect the vehicle: the photo is resized to the square input of the model as a whole (`vehicle_search` README, Section 7.1), so it must show one vehicle, cropped closely like the thumbnails of the index. The photo area is Gradio's image editor reduced to its crop tool. After an upload the crop frame opens at once; the user drags its handles to the vehicle and presses "Confirm crop". The editor keeps undo, redo, zoom and removal of the photo; the line below the photo shows the size of the photo that will be searched (after cropping) and a button that removes it, and one line of help asks for a close crop. A photo that is already a close crop can be searched without cropping. While the crop frame is open and not confirmed, the search uses the uncropped photo.
- **Search options.**

| Option | Behaviour |
|---|---|
| Scenario | The scenarios of the index, with their number of cameras; an index with several scenarios also offers all of them at once. The value is chosen from the list; the field does not accept typing |
| Cameras | "All cameras" (default) or a selection of cameras of the scenario, chosen from the list (the field does not accept typing); picking a camera replaces "All cameras", removing the last camera restores it |
| Number of results | 1 to 50 candidates listed (default 10) |
| Matching threshold | 0 to 1; sightings below it are not reported, and "Not found" is shown when none reaches it. The slider starts at the index's threshold (manifest `threshold`): 0.74 for the final S05 index (Section 1), and the helper text says that the default is set on validation data. The user can move it at any time. An index without a threshold (`null`) starts at 0, which means no cut, and the helper text says that no default is set for this index |

A number typed into the box of a slider outside its range is applied as the nearest end of the range and shown as such; an emptied box gets the applied value back. The camera filter also reacts to a camera removed with Backspace.

- **Search and Clear.** Search embeds the photo in the panel and ranks the sightings with the options in force. A change of any option after a search ranks the sightings again from the stored query embedding (`SearchResult.query`, `search_embedding`) without embedding the photo again. Clear removes the photo and the results; the options and the confirmed sightings stay. Options for which the index has no sightings (a camera that is not in the selected scenario) are not applied: a warning says so and the results stay as they were.

### 2.2 States of the results area

| State | Content |
|---|---|
| Empty | The three steps: upload one photo of the vehicle; review the ranked candidate sightings; confirm matches, or pick a suggested timeline |
| Results | Candidate list (left) and the detail of the selected candidate (right) |
| "Not found" | Banner with the best similarity against the threshold on a gauge, the three closest sightings marked "Not reported as matches", and suggestions on what to try |

**Candidate list.** The candidates at or above the threshold, ranked by similarity, as cards with rank, thumbnail, camera, synchronized time range, similarity bar and value. The badge gives the number of sightings above the threshold ("No threshold" without a cut), the footer "Showing k of N" with k the listed candidates and N the sightings above the threshold, followed by the number of rejected candidates; the list scrolls beyond six cards. The selected card is highlighted, a confirmed card carries a "Confirmed" mark. Selecting a card opens its detail and does not search again.

**Sighting detail.** Rank, camera, sighting id and similarity; the facts (synchronized time span, duration, frame range, scenario); three supporting frames of the sighting with the tracked vehicle box, each with its frame number and synchronized time; the query photo next to the sighting's thumbnail (the crop of its largest box); and the actions:

- **Confirm match** marks the sighting as a match of the current query; it is added to the timeline as Confirmed.
- **Reject** takes the sighting out of the list of the current query (and out of the confirmed sightings, the suggested timelines and the timeline); the next candidate moves up and takes the selection. Rejected sightings stay out when the options change and are not suggested as closest sightings or in a suggested timeline; a new search starts without rejections. When every sighting at or above the threshold is rejected (on this tab or with Remove on the Timeline tab), the result is "Not found" with the closest sightings that are not rejected, and the banner says so ("No sighting that is not rejected reaches the matching threshold ...").

The supporting frames are decoded from the videos only for the selected candidate (`sighting_frames` with `frames`): the first, middle and last, in time order, of the sighting's `embedding_frames` (the frames whose crops went into its embedding, which are the frames with its largest boxes) whose box does not touch the image border (within 2 px, "truncated" as in `experiments/crop_selection`); when fewer than three such frames are left, of all its embedding frames. Each shows a 16:9 window of the frame around the vehicle (three times the box, at least 480 px wide), so that the vehicle is visible at the size of the thumbnails; the box is drawn over the image in the colour of the design. The ranks shown are the ranks among all sightings, so that a rejection leaves a gap.

**"Not found".** When no sighting of the selected scenario and cameras reaches the threshold, the banner states the threshold and the closest similarity, and the gauge shows both on one scale. The three closest sightings are found by searching again without a cut and are listed below the banner (not selectable), so that the user can judge whether a lower threshold is worth trying.

**Time format.** Synchronized times are shown as `hh:mm:ss.s` (seconds with one decimal), for example `00:06:27.5`.

### 2.3 Timeline tab

The Timeline tab belongs to the **latest query** of the session (the latest search). It shows one of two states, as panels at the full width of the screen, following the design of the tab (`timeline_1_suggestions.png` and `timeline_2_filled.png`).

**State A, suggested timelines.**

- **Query card:** the thumbnail of the query photo, the label of the query ("Query 2", its number in the session, as used for the confirmed sightings before) and "No sightings on the timeline yet · scenario S05" ("all scenarios" without a scenario filter); when sightings of the query are confirmed, their number instead ("2 confirmed sightings · scenario S05") and a button **Back to timeline** (an addition to the design) that shows state B with the confirmed sightings.
- **Suggested timelines:** the number of suggestions shown ("3 found"), the explanatory paragraph, and up to three cards from `vehicle_search.suggest.suggest` for the current query, with the scenario, cameras and threshold of the Search list: the title "Suggestion A", "B" or "C" by rank, "Best match" on the first, the camera path in time order (consecutive repeats merged, `Suggestion.camera_path`), a box with Sightings, Cameras, Time span and Mean similarity (two decimals), and **Use this timeline** (filled accent button on the first card, outlined on the others). A time span reads "7.6 s" below 10 s, "48 s" below a minute, "1 min 12 s" below an hour and "2 h 5 min" beyond.
- **Or build the timeline yourself**, with **Go to Search**, which switches to the Search tab.
- **Messages** in place of the cards, each with Go to Search: before the first search, "No query yet"; when no sighting of the selected scenario and cameras (leaving out the rejected ones) reaches the threshold, "Nothing to suggest at this threshold" with the threshold, in the warning colours of "Not found"; after Clear, "Search again to see suggested timelines"; for an index without a linking, "No suggested timelines for this index".

**State B, the timeline.**

- **Summary card:** the query thumbnail and label; "Suggestion A · 5 sightings in 5 cameras · 1 confirmed, 4 suggested", or without a chosen suggestion "Confirmed sightings · 2 sightings in 2 cameras · 2 confirmed"; First seen (the earliest start, "00:01:09.7 · c026"), Last seen (the latest end) and Time span; **Change suggestion** (outlined). Playback is not part of this version, and the card has no button for it.
- **Cross-camera timeline:** the subtitle, the legend (Confirmed solid, Suggested dashed), a time axis and one lane per camera ("Camera c026"), the lanes in the order of each camera's first sighting in time. The axis runs from the earliest start rounded down to the latest end rounded up to its tick step, the smallest of 1, 2, 5, 10, 15, 20 and 30 s, 1, 2, 5, 10, 15, 20 and 30 min, 1, 2, 3, 6 and 12 h and 1 day that gives at most 10 intervals; the ticks are labelled `hh:mm:ss` (the end of the axis is not labelled) and drawn as vertical grid lines over the lanes. Each sighting is a block from its synchronized start to its end, labelled with its similarity: confirmed sightings solid in the mark colour, suggested ones with a dashed mark border and the tinted fill (`--vs-mark`, `--vs-mark-subtle`). A block is at least 44 px wide, so that the label of a short sighting stays readable, and it is anchored on the side nearer to the end of its lane, so that the minimum width never pushes it out of the lane. A chart with more than 8 lanes draws lower lanes (28 px instead of 40 px). When the timeline holds sightings of several scenarios (possible only with a multi-scenario index), each scenario has its own chart and axis under its name, since synchronized times are comparable only within a scenario.
- **Opened sighting:** selecting a block, or the sighting cell of a row, opens the sighting in a panel between the chart and the table: camera, sighting id, status, similarity; start, end, duration, frame range and scenario; the three supporting frames, chosen, decoded and cached as on the Search tab; the query photo next to the sighting's crop while the query keeps its photo (not after Clear, when the crop is shown alone); Confirm (suggested sightings only), Remove and a close button. The block and the row of the opened sighting are highlighted at once in the browser, and the panel is scrolled into view when it opens.
- **Sightings in order:** the badges "N confirmed" (success colours) and "N suggested" (accent, when any), **Add sighting** (outlined) and **Confirm all** (success outline, only when something is suggested); the columns #, Sighting (thumbnail and camera), Start, End, Duration ("7.6 s"), Since previous sighting, measured from the latest end of the earlier sightings of the scenario rather than from the row above ("–" for the first row, "overlaps" when the row starts before one of the earlier sightings ends, otherwise the time since the latest of them ended, "+6.1 s", and minutes beyond 60 s), Similarity, Status (Suggested or Confirmed badge), and per row Confirm (suggested rows only) and Remove. The rows are ordered by start time, then end time, then sighting id (by scenario first when there are several; the first row of each scenario then has "–"). Since rows are ordered by start time, the row above is not always the sighting that ends last: after A from 0 to 100 s and B from 10 to 20 s, C from 30 to 40 s overlaps A. A table with more than 10 rows draws lower rows (about 45 px instead of 67 px), since the suggestions of S05 can hold up to 32 sightings.
- **Footnote** under the table for the suggested rows that score below the threshold in force, for example "Sighting 5 scores 0.58 against the photo, below the matching threshold of 0.62. It is suggested because it matches the other sightings of this timeline." With several rows the sentence takes the plural; the scores of up to three rows are listed and the range of the scores of more ("Sightings 4, 6, 7 and 11 score 0.65 to 0.72 ..."). There is no footnote at the threshold 0 (no cut) or when no suggested row is below the threshold.

**Behaviour.**

| Action or event | Effect |
|---|---|
| Rows of the timeline | The confirmed sightings of the latest query (status Confirmed) and, when a suggestion is chosen, its sightings that are neither confirmed nor rejected (status Suggested). Confirmed sightings of earlier queries stay in the session but are not shown |
| Similarity of a row | The query's score of the sighting by the index's matching method, from the `Hit` of the search list (Confirm match) or of the suggestion (`Hit.score`); it is kept with the row, so that the timeline still shows after Clear. The tab shows no ranks: the ranks of the sightings of a suggestion count only the sightings that are not rejected (`vehicle_search/README.md`, Section 8.3) and would not match the ranks of the Search list, which leaves gaps for rejected sightings |
| Suggestions | Computed again with every ranking (search, option change, reject, remove), with the scenario, cameras and threshold of the Search list; the rejected sightings of the query are left out like sightings outside the camera filter (`exclude` of `suggest()`, Section 3) |
| Which state | State B when the timeline has rows and a suggestion is chosen, or when the query has confirmed sightings and Change suggestion has not been pressed since the last confirmation; state A otherwise |
| Use this timeline | Stores the chosen suggestion: its letter, group id and sightings at that moment. It never removes a confirmed sighting; choosing another suggestion replaces the suggested rows of the previous one only; it can be applied after sightings were confirmed (they keep the status Confirmed) |
| Change suggestion | The suggested rows leave, the confirmed ones stay, and the list (state A) is shown, with Back to timeline when sightings are confirmed |
| Confirm (row), Confirm all | Confirms the sighting for the query, also a sighting that is not listed on the Search tab (below the threshold or beyond the number of results); Confirm all confirms every suggested row, in time order. A listed card of a confirmed sighting shows "Confirmed" on the Search tab |
| Remove (row) | The same as Reject on the Search tab for the query: the sighting joins the rejected sightings (it leaves the Search list and the next candidate moves up), loses its confirmation, and leaves the timeline and the suggestions; this also holds for a sighting that is not listed. When none of the sightings of the chosen suggestion is left on the timeline, the choice is dropped and the list is shown |
| Confirm match, Reject on the Search tab | Shown on the timeline at once |
| Add sighting, Go to Search | Switch to the Search tab (the candidate list), where Confirm match adds a sighting to the timeline |
| Clear | The suggestions, the chosen suggestion and the suggested rows go (the query embedding is dropped); the confirmed rows stay and state B shows them; state A shows the message to search again |
| New search | A new timeline: no chosen suggestion, no rejections; the confirmed sightings of the previous query are no longer shown |
| Option change | The rows of a chosen suggestion stay as chosen; the suggestions and the footnote follow the new options |

### 2.4 Session state

Each browser session keeps its state on the server (`session.Session`):

| Field | Content |
|---|---|
| `queries` | Every searched photo (`Query`: `id` from 1 in search order and `thumb`, a thumbnail of 96 px as a data URI; the current query also keeps its `embedding` and the `photo` of 512 px, earlier queries only the id and the thumbnail) |
| `confirmed` | Confirmed sightings of all queries in confirmation order, as `Confirmation(sighting_id, query, hit)` with `query` the `Query.id` and `hit` the sighting's `Hit` with its score against that query (not part of the identity of a confirmation) |
| `current`, `options`, `result`, `selected`, `rejected`, `closest` | The query shown, the search options, its ranking, the selected sighting, the rejected sightings and the closest sightings of "Not found" |
| `suggestions` | The `SuggestionResult` of the current query under the options (rejected sightings left out); `None` without a current query or for an index without a linking |
| `chosen` | The chosen suggestion, `Chosen(letter, group, hits)`, as it was when chosen; `None` when none is chosen |
| `listing` | `True` after Change suggestion until the next confirmation, Back to timeline, Use this timeline, Clear or search |
| `opened` | The sighting id opened on the Timeline tab |
| `frames`, `opened_frames` | The supporting frames of the selected and of the opened sighting, `(sighting id, frames)`, each decoded once per selection (either is reused for the other when both show the same sighting) |

`session.timeline_rows()` derives the rows of the timeline (`Row(hit, status)`) from `queries`, `confirmed`, `chosen` and `rejected`, and `session.timeline_view()` the state shown ("none", "list" or "timeline").

### 2.5 Dark mode

The colours are CSS variables of the design (`tokens.css`, `--vs-*`), defined for light mode and under `.dark`. Gradio sets the class `dark` on the page when the browser prefers a dark colour scheme or when the address ends in `?__theme=dark` (`?__theme=light` forces light mode). The Gradio theme of the demo maps its own colour variables onto the same tokens, so the standard components follow without further rules.

---

## 3. Implementation

| File | Content |
|---|---|
| `app.py` | Command line, loading of the `Searcher`, Gradio layout and events |
| `session.py` | Session state and its transitions (search, option change, select, confirm, confirm all, reject, clear; on the Timeline tab use, change, back, open and close), without Gradio and without a model; every ranking scores the query once (`vehicle_search.search.score`) and computes the list and the closest sightings (`search_embedding` with these scores) and the suggestions (`vehicle_search.suggest.suggest`) from these scores |
| `render.py` | HTML of the header, the empty state, the cards and list, the detail, the "Not found" banner and gauge, and the Timeline tab (query card, suggestion cards, messages, summary, chart, opened sighting, table, footnote); time, span, gap and score formatting; the time axis; the window of a supporting frame |
| `icons.py` | Lucide icons (ISC license) as embedded SVG: search, upload, x, chevron-down, check, car, search-x |
| `tokens.css`, `style.css` | Design tokens; layout and component styles on the tokens |
| `ui_check.py` | Headless-browser check of the running demo with screenshots (Section 5) |
| `tests/` | Unit tests (Section 5) |

- **Standard and custom parts.** The photo, the options and the buttons are Gradio components restyled through CSS. The results area, the header and the Timeline tab are HTML rendered by `render.py`. A click on an element with a `data-action` in that HTML (a card, Confirm match, Reject; on the Timeline tab Use this timeline, Change suggestion, Back to timeline, a block or a sighting cell, Confirm, Remove, Confirm all, close, Add sighting, Go to Search) is passed to Python as an event with the action and the id (Gradio's `gr.HTML` with `js_on_load` and `trigger`). Both HTML parts send their clicks to the same handler (`on_action`), which returns the results, the timeline, the state and the selected tab (`gr.update(selected="search")` for Add sighting and Go to Search). The selected card, and the block and row of an opened sighting, are highlighted at once in the browser, and the scroll position of the list survives the update.
- **Images.** Thumbnails are served as files from the index directory (`thumbs/`); the query photo and the supporting frames are sent as JPEG data URIs, downscaled to 512 and 640 px.
- **Order of events.** All events that read or change the session state (search, clear, the clicks in the results and on the Timeline tab, option changes) belong to one concurrency group with a limit of 1, so they run one at a time in the order in which they reach the server. A search reaches the server later than the click, because the editor first sends its image; a search therefore uses the options the session holds (every option change sets them) rather than the widget values at the click, and a search clicked before a Clear that reached the server first is dropped (the page sends its count of clears with each search).
- **Sliders.** `app.Slider` is `gr.Slider` with an input step that clamps a value outside the range (and passes an empty box as missing) instead of raising Gradio's error, which would repeat on every later event; the handlers put the applied value back into the box.
- **Temporary files.** Gradio writes uploaded photos and the editor's images to files. The demo points Gradio to a temporary directory of its own (`GRADIO_TEMP_DIR`, created at start in the system's temporary folder) and removes it when the server stops; a stop by SIGTERM is handled like Ctrl+C for this. A `GRADIO_TEMP_DIR` set by the user is used as it is and not removed.
- **Image editor.** Gradio 6.33 shows the toolbar of its image editor, and with it the crop tool, only when the brush and the eraser are enabled; it also clears the editor only once when an event returns `None` for it, so Clear returns an empty editor value instead. The demo therefore enables a brush that paints fully transparent strokes of 1 px (so that neither strokes nor its cursor ring show) and hides the drawing tools in CSS, so that the toolbar holds the image tool alone. Two short scripts complete the editor: after an upload they open the crop tool, and after a change of the photo they fit it to the view (the editor does not refit after a crop). Both find the editor's controls by position, not by their labels, and depend on the pinned Gradio version.
- **Gradio's text styles.** The HTML parts sit inside Gradio's `.prose` container, whose table rules (borders on every cell) are stronger than a single class; the rules of the table on the Timeline tab are therefore written as `.gradio-container .prose .vs-table ...`.
- **Changes to `vehicle_search`.** `sighting_frames()` has two optional parameters: `box_color` (RGB, red by default as before; `None` for frames without the box), so that the demo draws the box itself over the window of the frame, and `frames` (frame numbers of the sighting to decode instead of `n` evenly spaced ones), for the embedding frames. Its tests cover both. `suggest()` and `suggest_embedding()` have the optional parameter `exclude`, sighting ids that are left out like sightings outside the filters (`vehicle_search/README.md`, Section 8.3); the default `None` leaves the suggestions unchanged. The demo passes the rejected sightings of the query. `search_embedding()` has the optional keyword `scores`, the query's scores from `score()`, used instead of scoring again (`vehicle_search/README.md`, Section 7.1); with them the demo scores the query once per ranking instead of two or three times (the list, the closest sightings, the suggestions).

---

## 4. Limitations

- No detector runs on the query photo; a photo with several vehicles or much background must be cropped by the user.
- The crop is applied only when it is confirmed in the editor; an open crop frame is ignored by the search.
- Sessions are held in the memory of one server process and are lost when it stops; search results and confirmations are not saved. Uploaded photos and the editor's images are written to the temporary directory of the server (Section 3) until it stops; a server that is killed (SIGKILL) or crashes leaves that directory behind.
- All events that touch a session run one at a time, across all sessions, which suits a local demo with one or a few users.
- A sighting with fewer than three untruncated embedding frames shows frames of all its embedding frames, which can show the vehicle cut at the border of the image (34 of the 2,652 sightings of S05, Section 5).
- A threshold of 0 means no cut, so sightings with a negative cosine similarity are never cut by the slider.
- The time format has no date: synchronized times are seconds within a scenario, comparable only within one scenario.
- The scripts around the image editor (Section 3) rely on the structure of Gradio 6.33.0; another Gradio version needs them checked again.
- The timeline belongs to the latest query: sightings confirmed for an earlier query stay in the session but are not shown, and a new search starts an empty timeline. The tab has no playback of the footage yet.
- Suggested timelines need an index with a linking (`vehicle_search/README.md`, Section 8); for another index the Timeline tab shows the confirmed sightings only. A suggestion is as good as the linking: it can join two vehicles that look alike or miss sightings of the vehicle.
- At most three suggestions are shown; the number of further candidate groups (`SuggestionResult.candidates`) is not shown.
- The timeline of several scenarios (one chart per scenario) is covered by the unit tests only, since every available index holds a single scenario.

---

## 5. Verification

Run on the machine of `vehicle_search` Section 6 (AMD Ryzen AI 9 HX 370, WSL2), with the S05 index `s05_finetuned` (fine-tuned SigLIP2-B 384, 2,652 sightings) and `--device cpu`.

**Unit tests.** `uv run pytest` runs 86 tests in about 3 s, without a model, a video or a server, on a synthetic index of nine sightings in two scenarios, and for the Timeline tab on the same index with a linking of five groups:

- formatting and HTML (`test_render.py`, 43): time and score formatting, the header (also for a manifest without `counts.cameras`), cards, list, detail, banner, gauge (also "Not found" after every match was rejected), empty state, the choice of the supporting frames (untruncated embedding frames first) and their window; for the Timeline tab the formats of ticks, spans and gaps, the time axis (round steps, at most 10 intervals), the state before a search, the suggestion cards (titles, Best match, buttons, camera path, stats), the messages when nothing is suggested, after Clear and for an index without a linking, the summary, the chart (ticks, lanes in order of first sighting, grid, blocks with their position, anchor and label), the table (columns, gaps measured from the latest end of the earlier sightings, statuses, actions), the footnote in its singular, plural and range forms, the timeline of confirmed sightings only, the opened sighting (also after Clear), two scenarios with a chart each, compact lanes and rows, and escaping;
- state transitions (`test_session.py`, 27): search, threshold, option change on the stored embedding, select without re-ranking, confirm once per query, reject with the next candidate moving up, rejecting every candidate ("Not found" with the closest sightings that are not rejected, also after Remove on the Timeline tab), "Not found" with the closest sightings, clear, the camera filter, a failed search or option change that leaves the session unchanged, earlier queries reduced to id and thumbnail; for the Timeline tab the suggestions following the ranking (equal to those of `vehicle_search`, with filters, threshold and rejected sightings), choosing a suggestion, another choice replacing the suggested rows only, Change suggestion and Back to timeline, confirm and confirm all (also of a sighting not listed), remove as a rejection (also of a sighting not listed), the opened sighting, Clear keeping the confirmed rows with their scores, a new search starting a new timeline, and option changes keeping the chosen rows; one scoring of the query per ranking (search, option change, also to "Not found", reject, remove; none for the transitions that do not rank), with the list, the closest sightings and the suggestions equal to those computed with a scoring for each part;
- the app (`test_app.py`, 16): command-line errors (missing files, an invalid index, a fine-tuned index without checkpoint, a file that is no checkpoint, manifests the screen cannot show), Clear and the remove button returning an empty editor value, the camera filter bound to `change` and ignoring unchanged values, one concurrency group for every event on the session, a failed option change shown as a warning, the clamping slider (also after Gradio rebuilds it from its class), the applied slider value put back into the box, a search with the session's options and a search from before a Clear dropped, and the clicks of the Timeline tab through `on_action` (choose, open with the frames decoded once, confirm, remove, confirm all, close, change, back, and the switch to the Search tab).

`vehicle_search` runs its own tests for `exclude` (`vehicle_search/README.md`, Section 8.4).

**Check in the browser.** `uv run python ui_check.py --photo <photo>` drives the running demo in headless Chromium (Playwright, in the dev group; once: `uv run playwright install chromium`) at 1440 × 900 px and saves screenshots to `cache/screenshots/`. With a crop of the red sedan of GT vehicle 408 from c023 as the photo, all 28 checks passed, in two runs:

| Step | Result |
|---|---|
| Empty state | Three steps shown |
| Upload | The crop tool opens; the crop is confirmed |
| Search | 10 candidates; the best one (c023, 0.86) selected with three supporting frames; c018, c020, c024, c025 and c026 follow, the cameras in which the backend verification found the same vehicle |
| Select the second candidate | Detail changes, list unchanged |
| Confirm, then reject the third candidate | Card marked "Confirmed"; the rejected card leaves the list, the next one moves up and is selected ("Showing 10 of 2,652 · 1 rejected") |
| Timeline tab | Lists the confirmed sighting with its query (now: the confirmed sighting is a Confirmed row of the timeline, see below) |
| Scenario and Cameras accept choices only (added after the two runs above) | Both fields are read-only, so a value can only be chosen from the list |
| Camera filter c018 and c020, then Backspace twice | Only these cameras listed; after the first Backspace only c018; after the second "All cameras" again |
| Threshold 0.5, then 0.99 | "34 above threshold"; then "Not found" with the gauge (best 0.86) and the three closest sightings |
| Threshold 2 typed, Number of results 100 typed, then emptied | Applied and shown as 1 and 50; the emptied box shows 50 again; later events work |
| Clear, twice with an upload and a search in between | Photo and results removed both times; Search afterwards warns and does not search; the confirmed sighting stays on the Timeline tab |
| Search, then at once Number of results 3 | 3 candidates listed, box 3 |
| Search, then at once Clear | Stays cleared |
| Dark mode (`?__theme=dark`) | The panels take the `.dark` colours |
| Network | No request leaves the app |

The same check against `s05_default` (generic SigLIP2-B 256, header "Re-ID: SigLIP2-B 256", started without `--checkpoint`) also passed 28 of 28. Further checks in the browser: dark mode follows the browser's colour-scheme preference; the editor's own removal button brings back the drop zone. The temporary directory of the server held the uploaded files while it ran and was removed when the server was stopped by SIGTERM. The server process did not appear among the GPU processes (`nvidia-smi`).

After Scenario and Cameras were limited to choices from their lists (`filterable=False`), the check has 29 checks: the camera filter step opens the list and picks each camera instead of typing its name, and the new step above checks that both fields are read-only. It passed 29 of 29 against `s05_finetuned` and against `s05_default`. By hand, the Scenario list opens with the scenario of the index and picking it closes the list without changing the cameras ("All cameras"); typed keys leave the value unchanged, and both fields show a pointer cursor and no text caret. Changing the scenario was not checked in the browser, since every available index holds a single scenario.

**Final index.** Against the final S05 index (cross-camera DBA, threshold 0.74, 2,448 sightings; Section 1), started with `--device cpu`, the check passed 29 of 29 after two of its checks were adapted to a slider that does not start at 0: the first search expects 10 candidates, or all sightings at or above the threshold when fewer reach it (7 for the c023 sedan, "7 above threshold"), and the reject step one candidate fewer. No other check was changed. By hand, in the same browser: the header shows "S05 · 19 cameras · 2,448 sightings · Re-ID: SigLIP2-B 384, fine-tuned"; the slider starts at 0.74 with the helper "The default is set on validation data."; the five best candidates (c023, c018, c024, c020 and c025) and their scores (0.88, 0.87, 0.87, 0.87, 0.84) equal those of `Searcher.search` on the same photo with the index's cross-camera DBA, whereas cosine similarity would give 0.89, 0.84, 0.84, 0.78 and 0.72 with only 4 sightings at or above 0.74. On the CPU, embedding the photo took 245 ms (median of 10), the search with cross-camera DBA 1.5 ms (top 10), loading the index and the model 6.4 s including the augmented gallery, and the time from the click on Search to the list in the browser 1.4 to 1.7 s, the supporting frames of the selected candidate included.

**Timeline tab.** `ui_check.py` runs the Timeline steps after the 29 checks above, on a new page (a new session), and adds 15 checks, 44 in total; `--timeline-threshold` sets the threshold of these steps. Against the final S05 index with its linking (Section 1), started with `--device cpu`, with the photo of vehicle 408 and `--timeline-threshold 0.65`, so that three suggestions are shown as in the design (at the index's threshold 0.74 the photo has one suggestion), all 44 checks passed, in three runs (the third after the corrections of "Not found" after rejections and of the time since previous sightings):

| Step | Result |
|---|---|
| Before a search | "No query yet" with Go to Search, which switches to the Search tab |
| Suggested timelines | "3 found"; Suggestion A (Best match, filled button): c017 → c018 → c020 → c022 → c023 → c025 → c024, 7 sightings in 7 cameras, 1 min 9 s, mean similarity 0.84; B: c016 → c021 → c026, 3 sightings, 0.64; C: 7 sightings in 4 cameras (c036 → c034 → c035 → c029 → c035 → c034 → c029), 0.58 |
| Use this timeline (A) | 7 lanes, 7 suggested blocks and rows; "Suggestion A · 7 sightings in 7 cameras · 7 suggested" |
| Confirm on the first row | Row and block Confirmed, badge "1 confirmed" |
| Remove on a row listed on the Search tab | The row leaves the timeline and the sighting the Search list ("Showing 9 of 10 · 1 rejected") |
| Threshold 0.82, above the lowest suggested score | Rows unchanged; footnote "Sighting 3 scores 0.81 against the photo, below the matching threshold of 0.82. It is suggested because it matches the other sightings of this timeline." |
| A block selected | The sighting opens between the chart and the table with its three supporting frames, the query photo and the crop; block and row highlighted |
| Change suggestion, then Back to timeline | The list shows "1 confirmed sighting · scenario S05"; Back to timeline shows the confirmed sighting alone ("Confirmed sightings · 1 sighting in 1 camera · 1 confirmed") |
| Suggestion A again, Confirm all | All 6 rows Confirmed; Confirm all no longer offered |
| Add sighting | The Search tab opens; the candidate S05_c021_001059, confirmed there, is on the timeline as Confirmed |
| Confirm match and Reject on the Search tab | The confirmed candidate appears as Confirmed and the rejected one leaves the timeline, at once |
| Dark mode | The chart card, the confirmed blocks and the lanes take the `.dark` colours |
| Network | No request leaves the app |

Of the 29 checks of the Search tab, two read the Timeline tab and were adapted to it: the confirmed sighting is a Confirmed row of the timeline of confirmed sightings, and it is still there after Clear. The other checks are unchanged. The same 44 checks also passed at the index's threshold (without `--timeline-threshold`; one suggestion, and the Add sighting step lowers the threshold to 0 to find a candidate that is not on the timeline). After the query was scored once per ranking (Section 3), both runs, at `--timeline-threshold 0.65` and at the index's threshold, passed 44 of 44 again. The server process did not appear among the GPU processes (`nvidia-smi`).

By hand, with the thumbnail of a sighting of the largest group of the index as the photo (32 sightings in 16 cameras over 6 min 26 s), Suggestion A fills 16 lanes, drawn lower, and 32 rows of about 45 px; blocks of sightings shorter than a second keep a readable label; the footnote names the 15 suggested sightings below 0.74 with the range of their scores (0.65 to 0.72). Rejecting all 7 candidates of the photo of vehicle 408 at the threshold 0.74 gives "Not found" on the Search tab ("No sighting that is not rejected reaches the matching threshold of 0.74. The closest other sighting scores 0.67.", closest sightings in c021, c026 and c036), and "Nothing to suggest at this threshold" on the Timeline tab. On the CPU, computing the suggestions with each ranking adds about 2.5 ms (3.5 ms against 1.0 ms for the list alone, median over 20 sighting embeddings used as queries, S05, threshold 0.74). Scoring the query once per ranking instead of once for each part brought one ranking (list, closest sightings and suggestions; the photo of vehicle 408 embedded once on the CPU, S05, top 10) from 3.0 to 2.4 ms at the threshold 0.74 and from 3.7 to 2.5 ms at 0.99, where "Not found" adds the closest sightings (medians of 200 calls of `session._ranking` and of the previous computation, timed alternately in one process, the same in two runs).

**Comparison with the design of the Timeline tab.** The screenshots of state A (`timeline_1_suggestions.png`), state B (`timeline_2_filled.png`), state B in dark mode and the opened sighting match the design in layout, spacing, type and colours. Remaining differences:

- The query card shows "Query 1" instead of the file name of the photo, which the image editor does not pass on (as on the Search tab).
- State B has no "Play timeline" button; playback is a later task.
- "Back to timeline" in the query card of state A, the messages of state A (no query, nothing to suggest, after Clear, no linking), the opened sighting, compact lanes and rows for large timelines, and one chart per scenario are additions to the design.
- The blocks and lanes have the small radius of the tokens (6 px), slightly rounder than the blocks of the design; the columns of the table are sized by their content, so they sit a few pixels from the positions of the design.
- The numbers are those of the index and the photo, not the examples of the design.

**Timings on the CPU** (fp32), server side: loading the index and the model 9.7 s; embedding of the photo 230 ms (median of 10); ranking again after an option change, with the rendering of the list, 0.4 ms (median of 20); supporting frames of a selected candidate (three embedding frames decoded, cut and encoded) 0.23 s (median over the 20 best sightings for the c023 sedan, 0.11 to 0.45 s).

**Supporting frames at the border.** Over the 2,652 sightings of `s05_finetuned`, taking the first, middle and last of all embedding frames would show at least one truncated box (within 2 px of the image border) in 1,115 sightings (42 %), mostly in the last of the three frames (900). Preferring untruncated embedding frames leaves 34 sightings (1.3 %) with such a frame, exactly those with fewer than three untruncated embedding frames.

**Comparison with the design.** The screenshots of the three states and of the results in dark mode match the design in layout, spacing, type and colours. Remaining differences:

- The photo area is the image editor of Gradio: with a photo it shows the editor's zoom, undo and removal buttons and the image tool, and the line below the photo shows the size of the searched photo instead of the file name, which the editor does not pass on. The crop step and its help line are additions to the design.
- The camera filter is a Gradio multi-select: a single selection reads as plain text ("All cameras"), several cameras appear as removable chips.
- The slider rows and the helper texts are a few pixels taller than in the design, and the threshold helper reads "No default is set for this index; 0 is no cut." for an index without a threshold ("The default is set on validation data." for the final index).
- The supporting frames show the window of the frame around the vehicle; the design shows placeholders for the frames.
