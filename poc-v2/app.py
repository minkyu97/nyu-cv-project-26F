"""Gradio PoC of the recommended v2 system design (REPORT.md §9.5). Build an index first with build_index.py.

  cd poc-v2
  ./run_safe.sh 8G logs/demo_app.log .venv/bin/python app.py --index index/S05_1000
  -> open http://localhost:7860 (WSL2 forwards localhost to the Windows browser)

Flow: query photo (upload, or a CityFlow vehicle picked from the dataset) -> 1. sightings (with their frames)
      -> 2. route candidates (cross-camera clusters) -> 3. confirm a sighting -> camera-pair time re-ranking
      -> timeline + map (+ a video of the route's clips on request). Only sightings / routes scoring at least the
      threshold (S02-tuned) are listed; none -> "Not found". A sighting keeps its number (#) in every tab.
"""
import argparse
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

import core  # noqa: E402
import help_text  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
ap.add_argument("--index", default=os.path.join(HERE, "index", "S05_1000"), help="directory written by build_index.py")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--gpu-fraction", type=float, default=0.3)
ap.add_argument("--share", action="store_true", help="create a public gradio.live link (off by default)")
ap.add_argument("--tau", type=float, default=None,
                help="route clustering threshold; another value than the index's re-clusters the stored embeddings at start")
ap.add_argument("--time-prior", choices=["ordered", "either"], default="ordered",
                help="camera-pair travel-time prior: 'ordered' = direction seen in training (as indexed), 'either' = either "
                     "direction (re-clusters at start; also used by the re-ranking of tab 3)")
args = ap.parse_args()

eng = core.Engine(args.index, args.gpu_fraction, tau=args.tau, time_prior=args.time_prior)
QUERIES = {q["label"]: q for q in eng.dataset_queries()}
EXAMPLE = next((lab for lab in QUERIES if lab.startswith("Vehicle 420 ")), next(iter(QUERIES), None))  # 6-camera route on S05
STEPS = help_text.steps(eng, core.NOT_FOUND_THRESHOLD, EXAMPLE)
TOPICS = [f"{i + 1}. {t}" for i, (t, _) in enumerate(STEPS)]


def mark(c):
    return "" if c is None else ("✓" if c else "✗")


def is_correct(j, src):
    gt = (src or {}).get("gt_id")
    return None if gt is None else eng.meta[j]["gt_id"] == gt


def span(m):
    return f"{m['t0']:.1f}–{m['t1']:.1f}"


# ── handlers ────────────────────────────────────────────────────────────────────────────────────────────────────
def pick_query(label):
    q = QUERIES.get(label)
    if q is None:
        return gr.update(), None
    return eng.query_crop(q), dict(cam=q["cam"], gt_id=q["gt_id"], cams=q["cams"])


def search(img, src, exclude, thr):
    if img is None:
        raise gr.Error("Upload a query photo or pick a dataset vehicle first.")
    q = eng.embed(img)
    ex = src["cam"] if (src and exclude) else None
    S_all = eng.sightings(q, ex)          # full ranking; a sighting's number (#) is its rank here, in every tab
    num = {j: r + 1 for r, (j, _) in enumerate(S_all)}
    S = [(j, s) for j, s in S_all if s >= thr]          # listed: sightings / routes scoring at least the threshold
    V = [(mem, s) for mem, s in eng.vehicles(q, ex) if s >= thr]
    top = S_all[0][1] if S_all else 0.0
    if S:
        status = [f"### {len(S)} sightings and {len(V)} route candidates at or above the threshold {thr:.3f} (best score {top:.3f})"]
    else:
        status = [f"### ⚠️ Not found: best sighting score {top:.3f} < threshold {thr:.3f}",
                  ("No sighting is listed" + (f", but {len(V)} route candidate(s) reach the threshold (tab 2)" if V else "")
                   + ". Lower the threshold and search again to see weaker candidates.")]
    if ex:
        status.append(f"Query camera **{ex}** is excluded from the results.")
    if src and src.get("gt_id") is not None:
        truth = set(src["cams"])
        hit = sorted({eng.meta[j]["cam"] for j, _ in S if is_correct(j, src)} & truth)
        vrank = next((k + 1 for k, (mem, _) in enumerate(V) if sum(is_correct(i, src) for i in mem) * 2 > len(mem)), None)
        status.append(f"Ground-truth check: vehicle {src['gt_id']} appears in {len(truth)} other indexed cameras; the listed sightings cover "
                      f"**{len(hit)}** of them ({', '.join(hit) or '-'}). First route candidate made up mostly of this vehicle: "
                      f"**{'route ' + str(vrank) if vrank else 'none'}**.")
    s_df = pd.DataFrame([{"#": r + 1, "Camera": eng.meta[j]["cam"], "Time (s)": span(eng.meta[j]), "Score": round(s, 3),
                          "Correct (GT)": mark(is_correct(j, src))} for r, (j, s) in enumerate(S)],
                        columns=["#", "Camera", "Time (s)", "Score", "Correct (GT)"])
    v_rows = []
    for r, (mem, s) in enumerate(V):
        cams = [eng.meta[i]["cam"] for i in mem]
        ok = [is_correct(i, src) for i in mem]
        v_rows.append({"Route": r + 1, "Score": round(s, 3), "Cameras": len(set(cams)), "Sightings": len(mem),
                       "Path: camera@start (sighting #)": " → ".join(f"{eng.meta[i]['cam']}@{eng.meta[i]['t0']:.0f}s (#{num[i]})" for i in mem),
                       "Correct (GT)": "" if ok[0] is None else f"{sum(ok)}/{len(ok)}"})
    v_df = pd.DataFrame(v_rows, columns=["Route", "Score", "Cameras", "Sightings", "Path: camera@start (sighting #)", "Correct (GT)"])
    res = dict(q=q, S=S, S_all=S_all, num=num, V=V, src=src, thr=thr, ex=ex)
    return ("\n\n".join(status), s_df, v_df, gr.update(choices=[str(r + 1) for r in range(len(V))], value=None),
            gr.update(choices=[str(r + 1) for r in range(len(S))], value=None), res, None, None, None, gr.update(choices=[], value=[]),
            None, "", None, gr.update(value=None, label=VIDEO_LABEL), None, "")


def _need(res):
    if not res:
        raise gr.Error("Run a search first.")


VIDEO_LABEL = "Route video (original clips of the route's sightings in time order, our tracker's box in green)"


def _figs(items, title):
    """Timeline + map of a route, the route itself (for the video button) and an emptied video player."""
    route = [it["j"] for it in items]
    items = sorted(items, key=lambda it: eng.meta[it["j"]]["t0"])
    return (core.fig_to_rgb(core.timeline_figure(eng, items, title)), core.fig_to_rgb(core.map_figure(eng, route, title)),
            dict(items=items, title=title), gr.update(value=None, label=VIDEO_LABEL))


def show_route(rank, res):
    if not rank or not res:  # selection cleared (e.g. by a new search): leave the plots as they are
        return gr.update(), gr.update(), gr.update(), gr.update()
    mem, s = res["V"][int(rank) - 1]
    items = [dict(j=i, num=res["num"][i], score=float(eng.G[i] @ res["q"]), correct=is_correct(i, res["src"])) for i in mem]
    return _figs(items, f"route candidate {rank} (score {s:.2f}): {len(mem)} sightings")


def route_video(shown, progress=gr.Progress()):
    if not shown or not shown["items"]:
        raise gr.Error("Show a route first: choose a route candidate (tab 2) or confirm a sighting (tab 3).")
    n = len(shown["items"])
    desc = f"cutting and encoding {n} clips"
    progress(0, desc=desc)
    path = eng.route_video(shown["items"], speed=1, progress=lambda f: progress(f, desc=desc))  # playback speed: browser
    return gr.update(value=path, label=f"Route video · {shown['title']}")


def confirm(rank, res):
    _need(res)
    if not rank:
        raise gr.Error("Select the number (#) of the sighting to confirm.")
    a, num = res["S_all"][int(rank) - 1][0], res["num"]
    reo = eng.reorder_by_time(res["S"], a)  # the listed sightings (score >= threshold), time-consistent ones first
    rows, labels = [], {}
    for j, s, ok in reo:
        m = eng.meta[j]
        lab = f"#{num[j]} {m['cam']} {m['t0']:.0f}s ({s:.2f})"
        labels[lab] = j
        travel = "confirmed" if j == a else ("consistent" if ok else "inconsistent")
        rows.append({"#": num[j], "Camera": m["cam"], "Time (s)": span(m), "Score": round(s, 3),
                     "Travel time": travel, "Correct (GT)": mark(is_correct(j, res["src"]))})
    chosen = eng.proposed_timeline(reo, a, res["thr"])
    res = dict(res, labels=labels, anchor=a, reo=[j for j, _, _ in reo])
    sel = [lab for lab, j in labels.items() if j in chosen]
    tl, mp, shown, vid = redraw(sel, res)
    note = "" if eng.prior is not None else " (this index has no camera-pair travel-time prior, so the order is unchanged)"
    return (pd.DataFrame(rows), gr.update(choices=list(labels), value=sel), tl, mp, shown, vid, res,
            f"Confirmed sighting **#{rank}** ({eng.meta[a]['cam']} {span(eng.meta[a])}s). Sightings consistent with the camera-pair travel time "
            f"were moved up{note}; every row keeps its number (#) from tab 1. "
            "Default timeline = the confirmed sighting + per camera the best time-consistent sighting above the threshold. "
            "Click a table row to see that sighting's frames.", None, "")


def redraw(selected, res):
    _need(res)
    if "labels" not in res:
        raise gr.Error("Confirm a sighting first.")
    js = sorted({res["labels"][s] for s in selected or []}, key=lambda j: eng.meta[j]["t0"])
    score = {j: s for j, s in res["S_all"]}
    items = [dict(j=j, num=res["num"][j], score=score[j], confirmed=j == res.get("anchor"), correct=is_correct(j, res["src"])) for j in js]
    return _figs(items, f"timeline after confirmation: {len(items)} sightings")


def frames(rank, res):
    if not rank or not res:  # cleared by a new search
        return gr.update(), gr.update()
    j, s = res["S_all"][int(rank) - 1]
    m = eng.meta[j]
    info = (f"**#{rank} {m['cam']}** · time {span(m)}s · frames {m['frames'][0]}–{m['frames'][1]} "
            f"({m['n']} frames) · score {s:.3f}" + ("" if m["gt_id"] is None else f" · GT vehicle {m['gt_id'] if m['gt_id'] >= 0 else 'none (unlabelled vehicle)'}"))
    return eng.support_frames(j), info


def row_clicked(res, evt: gr.SelectData):
    """Tab 1 / tab 3: a click on a table row shows the frames of that sighting below the table. The row is identified
    by its '#' column, so it stays right if the user sorts the table by another column."""
    if not res or not isinstance(evt.index, (list, tuple)) or not evt.row_value:
        return gr.update(), gr.update()
    return frames(str(int(float(evt.row_value[0]))), res)


def help_page(topic):
    i = TOPICS.index(topic)
    t, md = STEPS[i]
    return f"#### Step {i + 1} of {len(STEPS)} · {t}\n{md}", gr.update(interactive=i > 0), gr.update(interactive=i < len(STEPS) - 1)


def help_step(topic, d):
    return gr.update(value=TOPICS[min(max(TOPICS.index(topic) + d, 0), len(TOPICS) - 1)])


def help_toggle(is_open):
    return gr.update(visible=not is_open), not is_open, gr.update(value="✕ Close help" if not is_open else "❓ Help")


# Click on the timeline / map image -> browser full screen; click again or press Esc to return.
# Route video playback speed: the browser's <video>.playbackRate (Gradio's player has no speed control). A new video
# resets the rate, so it is applied again whenever a video in #route-vid loads or starts playing.
PAGE_JS = """
() => {
  window.__routeRate = 1;
  const apply = (e) => { if (e.target.closest && e.target.closest("#route-vid")) e.target.playbackRate = window.__routeRate; };
  document.addEventListener("loadedmetadata", apply, true);
  document.addEventListener("play", apply, true);
  document.addEventListener("click", (e) => {
    const img = e.target.closest(".zoomable img");
    if (!img) return;
    if (document.fullscreenElement) { document.exitFullscreen(); return; }
    const req = img.requestFullscreen || img.webkitRequestFullscreen;
    if (req) req.call(img);
  });
}
"""
SET_RATE_JS = """(s) => {
  window.__routeRate = parseFloat(s);
  document.querySelectorAll("#route-vid video").forEach((v) => { v.playbackRate = window.__routeRate; });
  return s;
}"""
ZOOM_CSS = """
.zoomable img { cursor: zoom-in; }
.zoomable img:fullscreen { width: 100vw; height: 100vh; object-fit: contain; background: white; cursor: zoom-out; }
"""

# ── UI ──────────────────────────────────────────────────────────────────────────────────────────────────────────
cfg = eng.cfg
with gr.Blocks(title="CityFlowV2 Vehicle Search PoC") as demo:
    with gr.Row(equal_height=True):
        gr.Markdown(f"## CityFlowV2 Vehicle Search PoC\nIndex: {cfg.get('scen') or 'user videos'} · {len(eng.cameras)} cameras × "
                    f"{cfg['max_frames']} frames · {len(eng.meta)} sightings · {len(eng.clusters)} multi-camera routes · "
                    f"{cfg['detector']} + {cfg['tracker']} + {cfg['reid']} · routes: τ {eng.tau:.2f}"
                    f"{' (re-clustered at start)' if eng.reclustered else ''} · travel-time prior "
                    f"{'off' if not eng.prior else ('either direction' if eng.time_mode == 'either' else 'ordered camera pairs')}")
        help_btn = gr.Button("❓ Help", size="sm", scale=0, min_width=130)
    help_open = gr.State(False)
    with gr.Column(visible=False) as help_panel:
        with gr.Group():
            h_topic = gr.Radio(TOPICS, value=TOPICS[0], label="Tutorial topics", info="read in order, or jump to a topic")
            h_md = gr.Markdown(help_page(TOPICS[0])[0])
            with gr.Row():
                h_prev = gr.Button("◀ Previous", size="sm", interactive=False)
                h_next = gr.Button("Next ▶", size="sm")
                h_example = gr.Button("Load example query", size="sm", visible=EXAMPLE is not None)
                h_close = gr.Button("Close help", size="sm")
        with gr.Accordion("All topics on one page", open=False):
            gr.Markdown(help_text.full_reference(STEPS))
    src_state, res_state, shown_state = gr.State(None), gr.State(None), gr.State(None)
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            q_img = gr.Image(label="Query photo (upload)", type="numpy", height=240, format="png")  # lossless: webp (default) shifts scores
            q_pick = gr.Dropdown(choices=list(QUERIES), label="...or pick a vehicle from the dataset (ground truth shown)", value=None,
                                 info="vehicles seen by ≥ 2 indexed cameras; results are marked ✓ / ✗")
            exclude = gr.Checkbox(value=True, label="Exclude the camera that took the query (dataset picks)",
                                  info="otherwise the query finds itself")
            thr = gr.Slider(0.3, 0.95, value=core.NOT_FOUND_THRESHOLD, step=0.005, label=f"Score threshold (tuned on S02: {core.NOT_FOUND_THRESHOLD})",
                            info="only sightings and routes scoring at least this are listed; none → 'Not found'")
            go = gr.Button("Search", variant="primary")
        with gr.Column(scale=3):
            status = gr.Markdown()
            with gr.Tab("1. Sightings"):
                s_df = gr.Dataframe(interactive=False, label="Sightings at or above the threshold · click a row to see its frames below")
                f_info = gr.Markdown()
                f_gal = gr.Gallery(columns=3, height=300, label="First · largest box · last frame")
            with gr.Tab("2. Route candidates"):
                v_df = gr.Dataframe(interactive=False, wrap=True, label="Route candidates at or above the threshold")
                v_pick = gr.Dropdown(label="Route candidate", choices=[], info="the timeline and map below show this route as soon as you choose")
            with gr.Tab("3. Confirm a sighting"):
                with gr.Row():
                    c_pick = gr.Dropdown(label="Sighting # you confirm", choices=[], info="one you checked in tab 1")
                    c_go = gr.Button("Confirm")
                c_msg = gr.Markdown()
                c_df = gr.Dataframe(interactive=False, label="Listed sightings, re-ranked · click a row to see its frames below")
                c_f_info = gr.Markdown()
                c_f_gal = gr.Gallery(columns=3, height=300, label="First · largest box · last frame")
                c_sel = gr.CheckboxGroup(label="Sightings on the timeline", choices=[], info="tick / untick, then press Redraw timeline")
                t_go = gr.Button("Redraw timeline")
            with gr.Row():
                tl_plot = gr.Image(label="Timeline (synchronized time) · click to view full screen", type="numpy", format="png",
                                   interactive=False, buttons=["fullscreen", "download"], elem_classes="zoomable")
                map_plot = gr.Image(label="Map (camera positions from calibration) · click to view full screen", type="numpy", format="png",
                                    interactive=False, buttons=["fullscreen", "download"], elem_classes="zoomable")
            with gr.Row(equal_height=True):
                vid_btn = gr.Button("▶ Make a video of the route shown above", scale=3)
                vid_rate = gr.Radio(["0.5x", "1x", "2x", "4x"], value="1x", label="Playback speed", scale=1, min_width=260)
            route_vid = gr.Video(label=VIDEO_LABEL, interactive=False, autoplay=True, height=480, elem_id="route-vid")

    help_btn.click(help_toggle, help_open, [help_panel, help_open, help_btn])
    h_close.click(lambda: help_toggle(True), None, [help_panel, help_open, help_btn])
    h_topic.change(help_page, h_topic, [h_md, h_prev, h_next])
    h_prev.click(lambda t: help_step(t, -1), h_topic, h_topic)
    h_next.click(lambda t: help_step(t, 1), h_topic, h_topic)
    h_example.click(lambda: gr.update(value=EXAMPLE), None, q_pick)  # q_pick.change then loads the crop
    q_pick.change(pick_query, [q_pick], [q_img, src_state])
    q_img.upload(lambda: None, None, src_state)  # a user photo has no known camera / GT
    go.click(search, [q_img, src_state, exclude, thr],
             [status, s_df, v_df, v_pick, c_pick, res_state, tl_plot, map_plot, c_df, c_sel, f_gal, f_info,
              shown_state, route_vid, c_f_gal, c_f_info])
    v_pick.change(show_route, [v_pick, res_state], [tl_plot, map_plot, shown_state, route_vid])
    c_go.click(confirm, [c_pick, res_state], [c_df, c_sel, tl_plot, map_plot, shown_state, route_vid, res_state, c_msg, c_f_gal, c_f_info])
    t_go.click(redraw, [c_sel, res_state], [tl_plot, map_plot, shown_state, route_vid])
    vid_btn.click(route_video, shown_state, route_vid)
    vid_rate.change(None, vid_rate, None, js=SET_RATE_JS)  # browser only: no server round trip
    s_df.select(row_clicked, res_state, [f_gal, f_info])  # a click on a table row shows that sighting's frames below
    c_df.select(row_clicked, res_state, [c_f_gal, c_f_info])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(server_name=args.host, server_port=args.port, share=args.share, js=PAGE_JS, css=ZOOM_CSS)
