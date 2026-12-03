# Vehicle search demo

`demo/` is the user interface of the vehicle search system, built with Gradio. The user uploads one photo of a vehicle, crops it to the vehicle, and receives the **sightings** of the index ranked by similarity: each with its camera, synchronized time span, supporting frames and a crop to compare with the photo, or **"Not found"** when no sighting reaches the matching threshold. A sighting is one tracklet of a vehicle in one camera (`vehicle_search/README.md`, Section 4).

The demo reads an index built by `vehicle_search` and uses its search API (`vehicle_search.search`, Section 7 of its README) for every embedding, score and ranking; it adds the screen, the session state of a user, and the rendering of the results. The similarity shown is the score of the index's matching method (`manifest["matching"]`): cosine similarity, or, for an index built with cross-camera DBA, the cosine similarity with the augmented sighting embeddings.

| Tab | Content |
|---|---|
| Search | Complete: query photo with a crop step, search options, candidate list, sighting detail, "Not found" |
| Timeline | Placeholder: lists the sightings confirmed on the Search tab (the timeline itself is a later task) |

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

The final index of the system is the S05 index of `experiments/matching_threshold`: YOLO26x, NMS at IoU 0.40, BoT-SORT, the fine-tuned SigLIP2-B 384 embedder, cross-camera DBA as the matching method and the threshold 0.74 (its README, Sections 7.1 and 7.5). It is built outside the repository and passed with `--index` and `--checkpoint` like any other index.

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

The layout, spacing, type and colours follow the design of the Search tab (three states at 1440 px, light and dark mode). The header shows the name, the tagline and the facts of the loaded index read from its manifest: scenarios, number of cameras, number of sightings and the Re-ID model (for example "SigLIP2-B 384, fine-tuned").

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

- **Confirm match** marks the sighting as a match of the current query; it is listed on the Timeline tab.
- **Reject** takes the sighting out of the list of the current query (and out of the confirmed sightings); the next candidate moves up and takes the selection. Rejected sightings stay out when the options change and are not suggested as closest sightings; a new search starts without rejections.

The supporting frames are decoded from the videos only for the selected candidate (`sighting_frames` with `frames`): the first, middle and last, in time order, of the sighting's `embedding_frames` (the frames whose crops went into its embedding, which are the frames with its largest boxes) whose box does not touch the image border (within 2 px, "truncated" as in `experiments/crop_selection`); when fewer than three such frames are left, of all its embedding frames. Each shows a 16:9 window of the frame around the vehicle (three times the box, at least 480 px wide), so that the vehicle is visible at the size of the thumbnails; the box is drawn over the image in the colour of the design. The ranks shown are the ranks among all sightings, so that a rejection leaves a gap.

**"Not found".** When no sighting of the selected scenario and cameras reaches the threshold, the banner states the threshold and the closest similarity, and the gauge shows both on one scale. The three closest sightings are found by searching again without a cut and are listed below the banner (not selectable), so that the user can judge whether a lower threshold is worth trying.

**Time format.** Synchronized times are shown as `hh:mm:ss.s` (seconds with one decimal), for example `00:06:27.5`.

### 2.3 Timeline tab and session state

The Timeline tab currently lists the confirmed sightings with their number, sighting ids and the query they belong to. Each browser session keeps its state on the server (`session.Session`):

| Field | Content |
|---|---|
| `queries` | Every searched photo (`Query`: `id` from 1 in search order and `thumb`, a thumbnail of 96 px as a data URI; the current query also keeps its `embedding` and the `photo` of 512 px, earlier queries only the id and the thumbnail) |
| `confirmed` | Confirmed sightings in confirmation order, as `Confirmation(sighting_id, query)` with `query` the `Query.id` |
| `current`, `options`, `result`, `selected`, `rejected`, `closest` | The query shown, the search options, its ranking, the selected sighting, the rejected sightings and the closest sightings of "Not found" |

The timeline task reads `queries` and `confirmed`; times and cameras of a confirmed sighting come from the index by its id.

### 2.4 Dark mode

The colours are CSS variables of the design (`tokens.css`, `--vs-*`), defined for light mode and under `.dark`. Gradio sets the class `dark` on the page when the browser prefers a dark colour scheme or when the address ends in `?__theme=dark` (`?__theme=light` forces light mode). The Gradio theme of the demo maps its own colour variables onto the same tokens, so the standard components follow without further rules.

---

## 3. Implementation

| File | Content |
|---|---|
| `app.py` | Command line, loading of the `Searcher`, Gradio layout and events |
| `session.py` | Session state and its transitions (search, option change, select, confirm, reject, clear), without Gradio and without a model; every ranking through `vehicle_search.search.search_embedding` |
| `render.py` | HTML of the header, the empty state, the cards and list, the detail, the "Not found" banner and gauge and the Timeline placeholder; time and score formatting; the window of a supporting frame |
| `icons.py` | Lucide icons (ISC license) as embedded SVG: search, upload, x, chevron-down, check, car, search-x |
| `tokens.css`, `style.css` | Design tokens; layout and component styles on the tokens |
| `ui_check.py` | Headless-browser check of the running demo with screenshots (Section 5) |
| `tests/` | Unit tests (Section 5) |

- **Standard and custom parts.** The photo, the options and the buttons are Gradio components restyled through CSS. The results area, the header and the Timeline placeholder are HTML rendered by `render.py`. A click on a card or on Confirm match / Reject in that HTML is passed to Python as an event with the action and the sighting id (Gradio's `gr.HTML` with `js_on_load` and `trigger`); the selected card is highlighted at once in the browser, and the scroll position of the list survives the update.
- **Images.** Thumbnails are served as files from the index directory (`thumbs/`); the query photo and the supporting frames are sent as JPEG data URIs, downscaled to 512 and 640 px.
- **Order of events.** All events that read or change the session state (search, clear, select, confirm, reject, option changes) belong to one concurrency group with a limit of 1, so they run one at a time in the order in which they reach the server. A search reaches the server later than the click, because the editor first sends its image; a search therefore uses the options the session holds (every option change sets them) rather than the widget values at the click, and a search clicked before a Clear that reached the server first is dropped (the page sends its count of clears with each search).
- **Sliders.** `app.Slider` is `gr.Slider` with an input step that clamps a value outside the range (and passes an empty box as missing) instead of raising Gradio's error, which would repeat on every later event; the handlers put the applied value back into the box.
- **Temporary files.** Gradio writes uploaded photos and the editor's images to files. The demo points Gradio to a temporary directory of its own (`GRADIO_TEMP_DIR`, created at start in the system's temporary folder) and removes it when the server stops; a stop by SIGTERM is handled like Ctrl+C for this. A `GRADIO_TEMP_DIR` set by the user is used as it is and not removed.
- **Image editor.** Gradio 6.33 shows the toolbar of its image editor, and with it the crop tool, only when the brush and the eraser are enabled; it also clears the editor only once when an event returns `None` for it, so Clear returns an empty editor value instead. The demo therefore enables a brush that paints fully transparent strokes of 1 px (so that neither strokes nor its cursor ring show) and hides the drawing tools in CSS, so that the toolbar holds the image tool alone. Two short scripts complete the editor: after an upload they open the crop tool, and after a change of the photo they fit it to the view (the editor does not refit after a crop). Both find the editor's controls by position, not by their labels, and depend on the pinned Gradio version.
- **Changes to `vehicle_search`.** `sighting_frames()` has two optional parameters: `box_color` (RGB, red by default as before; `None` for frames without the box), so that the demo draws the box itself over the window of the frame, and `frames` (frame numbers of the sighting to decode instead of `n` evenly spaced ones), for the embedding frames. Its tests cover both.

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
- The Timeline tab lists the confirmed sightings only; the timeline, suggested timelines and video playback are not part of this version.

---

## 5. Verification

Run on the machine of `vehicle_search` Section 6 (AMD Ryzen AI 9 HX 370, WSL2), with the S05 index `s05_finetuned` (fine-tuned SigLIP2-B 384, 2,652 sightings) and `--device cpu`.

**Unit tests.** `uv run pytest` runs 54 tests in about 2 s, without a model, a video or a server, on a synthetic index of nine sightings in two scenarios:

- formatting and HTML (`test_render.py`, 25): time and score formatting, the header (also for a manifest without `counts.cameras`), cards, list, detail, banner, gauge, empty state and Timeline placeholder (including escaping), the choice of the supporting frames (untruncated embedding frames first) and their window;
- state transitions (`test_session.py`, 14): search, threshold, option change on the stored embedding, select without re-ranking, confirm once per query, reject with the next candidate moving up, rejecting every candidate, "Not found" with the closest sightings, clear, the camera filter, a failed search or option change that leaves the session unchanged, earlier queries reduced to id and thumbnail;
- the app (`test_app.py`, 15): command-line errors (missing files, an invalid index, a fine-tuned index without checkpoint, a file that is no checkpoint, manifests the screen cannot show), Clear and the remove button returning an empty editor value, the camera filter bound to `change` and ignoring unchanged values, one concurrency group for every event on the session, a failed option change shown as a warning, the clamping slider (also after Gradio rebuilds it from its class), the applied slider value put back into the box, a search with the session's options and a search from before a Clear dropped.

**Check in the browser.** `uv run python ui_check.py --photo <photo>` drives the running demo in headless Chromium (Playwright, in the dev group; once: `uv run playwright install chromium`) at 1440 × 900 px and saves screenshots to `cache/screenshots/`. With a crop of the red sedan of GT vehicle 408 from c023 as the photo, all 28 checks passed, in two runs:

| Step | Result |
|---|---|
| Empty state | Three steps shown |
| Upload | The crop tool opens; the crop is confirmed |
| Search | 10 candidates; the best one (c023, 0.86) selected with three supporting frames; c018, c020, c024, c025 and c026 follow, the cameras in which the backend verification found the same vehicle |
| Select the second candidate | Detail changes, list unchanged |
| Confirm, then reject the third candidate | Card marked "Confirmed"; the rejected card leaves the list, the next one moves up and is selected ("Showing 10 of 2,652 · 1 rejected") |
| Timeline tab | Lists the confirmed sighting with its query |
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

**Timings on the CPU** (fp32), server side: loading the index and the model 9.7 s; embedding of the photo 230 ms (median of 10); ranking again after an option change, with the rendering of the list, 0.4 ms (median of 20); supporting frames of a selected candidate (three embedding frames decoded, cut and encoded) 0.23 s (median over the 20 best sightings for the c023 sedan, 0.11 to 0.45 s).

**Supporting frames at the border.** Over the 2,652 sightings of `s05_finetuned`, taking the first, middle and last of all embedding frames would show at least one truncated box (within 2 px of the image border) in 1,115 sightings (42 %), mostly in the last of the three frames (900). Preferring untruncated embedding frames leaves 34 sightings (1.3 %) with such a frame, exactly those with fewer than three untruncated embedding frames.

**Comparison with the design.** The screenshots of the three states and of the results in dark mode match the design in layout, spacing, type and colours. Remaining differences:

- The photo area is the image editor of Gradio: with a photo it shows the editor's zoom, undo and removal buttons and the image tool, and the line below the photo shows the size of the searched photo instead of the file name, which the editor does not pass on. The crop step and its help line are additions to the design.
- The camera filter is a Gradio multi-select: a single selection reads as plain text ("All cameras"), several cameras appear as removable chips.
- The slider rows and the helper texts are a few pixels taller than in the design, and the threshold helper reads "No default is set for this index; 0 is no cut." for an index without a threshold ("The default is set on validation data." for the final index).
- The supporting frames show the window of the frame around the vehicle; the design shows placeholders for the frames.
