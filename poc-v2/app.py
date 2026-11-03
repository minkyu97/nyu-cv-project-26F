"""Gradio PoC of the recommended v2 system design (REPORT.md §9.5). Build an index first with build_index.py.

  cd poc-v2
  ./run_safe.sh 8G logs/demo_app.log .venv/bin/python app.py --index index/S05_1000
  -> open http://localhost:7860 (WSL2 forwards localhost to the Windows browser)

Flow: query photo (upload, or a CityFlow vehicle picked from the dataset) -> 1. sightings (tracklet top-K)
      2. vehicle candidates (cross-camera clusters = routes) -> 3. confirm one sighting -> camera-pair time
      re-ranking -> timeline + map -> 4. supporting frames with boxes. "Not found" below the S02 threshold.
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
args = ap.parse_args()

eng = core.Engine(args.index, args.gpu_fraction)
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


def search(img, src, exclude, topk, thr):
    if img is None:
        raise gr.Error("Upload a query photo or pick a dataset vehicle first.")
    topk = int(topk)
    q = eng.embed(img)
    ex = src["cam"] if (src and exclude) else None
    S, V = eng.sightings(q, ex)[:topk], eng.vehicles(q, ex)[:topk]
    top = S[0][1] if S else 0.0
    n_above = sum(s >= thr for _, s in S)
    if top >= thr:
        status = [f"### {n_above} candidate sightings (best score {top:.3f} ≥ threshold {thr:.3f})"]
    else:
        status = [f"### ⚠️ Not found: best score {top:.3f} < threshold {thr:.3f}", "The lists below are below-threshold candidates, for reference only."]
    if ex:
        status.append(f"Query camera **{ex}** is excluded from the results.")
    if src and src.get("gt_id") is not None:
        truth = set(src["cams"])
        hit = sorted({eng.meta[j]["cam"] for j, _ in S if is_correct(j, src)} & truth)
        vrank = next((k + 1 for k, (mem, _) in enumerate(V) if sum(is_correct(i, src) for i in mem) * 2 > len(mem)), None)
        status.append(f"Ground-truth check: vehicle {src['gt_id']} appears in {len(truth)} other indexed cameras; the top-{topk} sightings cover "
                      f"**{len(hit)}** of them ({', '.join(hit) or '-'}). First vehicle candidate made up mostly of this vehicle: "
                      f"**{'#' + str(vrank) if vrank else 'none'}**.")
    s_gal = [(eng.thumb_rgb(j), f"#{r + 1} {eng.meta[j]['cam']} {eng.meta[j]['t0']:.0f}s {s:.2f} {mark(is_correct(j, src))}") for r, (j, s) in enumerate(S)]
    s_df = pd.DataFrame([{"Rank": r + 1, "Camera": eng.meta[j]["cam"], "Time (s)": span(eng.meta[j]), "Score": round(s, 3),
                          "Above threshold": "yes" if s >= thr else "no", "Track": eng.meta[j]["track"], "Correct (GT)": mark(is_correct(j, src))}
                         for r, (j, s) in enumerate(S)])
    v_gal, v_rows = [], []
    for r, (mem, s) in enumerate(V):
        rep = max(mem, key=lambda i: float(eng.G[i] @ q))
        cams = [eng.meta[i]["cam"] for i in mem]
        v_gal.append((eng.thumb_rgb(rep), f"#{r + 1} {len(set(cams))} cams {s:.2f}"))
        ok = [is_correct(i, src) for i in mem]
        v_rows.append({"Rank": r + 1, "Score": round(s, 3), "Cameras": len(set(cams)), "Sightings": len(mem),
                       "Route": " → ".join(f"{eng.meta[i]['cam']}@{eng.meta[i]['t0']:.0f}s" for i in mem),
                       "Correct (GT)": "" if ok[0] is None else f"{sum(ok)}/{len(ok)}"})
    res = dict(q=q, S=S, V=V, src=src, thr=thr, ex=ex, topk=topk)
    ranks = [str(r + 1) for r in range(len(S))]
    return ("\n\n".join(status), s_gal, s_df, v_gal, pd.DataFrame(v_rows), gr.update(choices=[str(r + 1) for r in range(len(V))], value=None),
            gr.update(choices=ranks, value=None), gr.update(choices=ranks, value=None), res, None, None, None, gr.update(choices=[], value=[]))


def _need(res):
    if not res:
        raise gr.Error("Run a search first.")


def _figs(items, title):
    route = [it["j"] for it in items]
    return core.fig_to_rgb(core.timeline_figure(eng, items, title)), core.fig_to_rgb(core.map_figure(eng, route, title))


def show_route(rank, res):
    if not rank or not res:  # selection cleared (e.g. by a new search): leave the plots as they are
        return gr.update(), gr.update()
    mem, s = res["V"][int(rank) - 1]
    items = [dict(j=i, score=float(eng.G[i] @ res["q"]), correct=is_correct(i, res["src"])) for i in mem]
    return _figs(items, f"vehicle candidate #{rank} (score {s:.2f}): route of {len(mem)} sightings")


def confirm(rank, res):
    _need(res)
    if not rank:
        raise gr.Error("Select the rank of the sighting to confirm.")
    a = res["S"][int(rank) - 1][0]
    reo = eng.reorder_by_time(eng.sightings(res["q"], res["ex"]), a)[:res["topk"]]
    rows, labels = [], {}
    for k, (j, s, ok) in enumerate(reo):
        m = eng.meta[j]
        lab = f"{k + 1}. {m['cam']} {m['t0']:.0f}s ({s:.2f})"
        labels[lab] = j
        rows.append({"New rank": k + 1, "Camera": m["cam"], "Time (s)": span(m), "Score": round(s, 3),
                     "Travel time": "confirmed" if j == a else ("consistent" if ok else "inconsistent"), "Correct (GT)": mark(is_correct(j, res["src"]))})
    chosen = eng.proposed_timeline(reo, a, res["thr"])
    res = dict(res, labels=labels, anchor=a)
    sel = [lab for lab, j in labels.items() if j in chosen]
    tl, mp = redraw(sel, res)
    note = "" if eng.prior is not None else " (this index has no camera-pair travel-time prior, so the order is unchanged)"
    return (pd.DataFrame(rows), gr.update(choices=list(labels), value=sel), tl, mp, res,
            f"Confirmed sighting: **{eng.meta[a]['cam']} {span(eng.meta[a])}s**. Candidates consistent with the camera-pair travel time were moved up{note}. "
            "Default timeline = the confirmed sighting + per camera the best time-consistent sighting above the threshold.")


def redraw(selected, res):
    _need(res)
    if "labels" not in res:
        raise gr.Error("Confirm a sighting first.")
    js = sorted({res["labels"][s] for s in selected or []}, key=lambda j: eng.meta[j]["t0"])
    score = {j: s for j, s in res["S"]} | {j: float(eng.G[j] @ res["q"]) for j in js}
    items = [dict(j=j, score=score[j], confirmed=j == res.get("anchor"), correct=is_correct(j, res["src"])) for j in js]
    return _figs(items, f"timeline after confirmation: {len(items)} sightings")


def frames(rank, res):
    _need(res)
    if not rank:
        raise gr.Error("Select a sighting rank.")
    j, s = res["S"][int(rank) - 1]
    m = eng.meta[j]
    info = (f"**#{rank} {m['cam']}** · track {m['track']} · time {span(m)}s · frames {m['frames'][0]}–{m['frames'][1]} "
            f"({m['n']} frames) · score {s:.3f}" + ("" if m["gt_id"] is None else f" · GT vehicle {m['gt_id'] if m['gt_id'] >= 0 else 'none (unlabelled vehicle)'}"))
    return eng.support_frames(j), info


def help_page(topic):
    i = TOPICS.index(topic)
    t, md = STEPS[i]
    return f"#### Step {i + 1} of {len(STEPS)} · {t}\n{md}", gr.update(interactive=i > 0), gr.update(interactive=i < len(STEPS) - 1)


def help_step(topic, d):
    return gr.update(value=TOPICS[min(max(TOPICS.index(topic) + d, 0), len(TOPICS) - 1)])


def help_toggle(is_open):
    return gr.update(visible=not is_open), not is_open, gr.update(value="✕ Close help" if not is_open else "❓ Help")


# Click on the timeline / map image -> browser full screen; click again or press Esc to return.
ZOOM_JS = """
() => {
  document.addEventListener("click", (e) => {
    const img = e.target.closest(".zoomable img");
    if (!img) return;
    if (document.fullscreenElement) { document.exitFullscreen(); return; }
    const req = img.requestFullscreen || img.webkitRequestFullscreen;
    if (req) req.call(img);
  });
}
"""
ZOOM_CSS = """
.zoomable img { cursor: zoom-in; }
.zoomable img:fullscreen { width: 100vw; height: 100vh; object-fit: contain; background: white; cursor: zoom-out; }
"""

# ── UI ──────────────────────────────────────────────────────────────────────────────────────────────────────────
cfg = eng.cfg
with gr.Blocks(title="CityFlowV2 Vehicle Search PoC") as demo:
    with gr.Row(equal_height=True):
        gr.Markdown(f"## CityFlowV2 Vehicle Search PoC\nIndex: {cfg.get('scen') or 'user videos'} · {len(eng.cameras)} cameras × "
                    f"{cfg['max_frames']} frames · {len(eng.meta)} tracklets · {len(eng.clusters)} multi-camera vehicles · "
                    f"{cfg['detector']} + {cfg['tracker']} + {cfg['reid']} · travel-time prior {'on' if eng.prior else 'off'}")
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
    src_state, res_state = gr.State(None), gr.State(None)
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            q_img = gr.Image(label="Query photo (upload)", type="numpy", height=240, format="png")  # lossless: webp (default) shifts scores
            q_pick = gr.Dropdown(choices=list(QUERIES), label="...or pick a vehicle from the dataset (ground truth shown)", value=None,
                                 info="vehicles seen by ≥ 2 indexed cameras; results are marked ✓ / ✗")
            exclude = gr.Checkbox(value=True, label="Exclude the camera that took the query (dataset picks)",
                                  info="otherwise the query finds itself")
            topk = gr.Slider(5, 30, value=10, step=1, label="Top K", info="sightings / vehicle candidates listed")
            thr = gr.Slider(0.3, 0.95, value=core.NOT_FOUND_THRESHOLD, step=0.005, label=f"'Not found' threshold (tuned on S02: {core.NOT_FOUND_THRESHOLD})",
                            info="best score below this → 'Not found'")
            go = gr.Button("Search", variant="primary")
        with gr.Column(scale=3):
            status = gr.Markdown()
            with gr.Tab("1. Sightings (tracklets)"):
                s_gal = gr.Gallery(columns=5, height=310, label="Top-K sightings")
                s_df = gr.Dataframe(interactive=False)
            with gr.Tab("2. Vehicle candidates (routes)"):
                v_gal = gr.Gallery(columns=5, height=310, label="Top-K vehicles (cross-camera clusters)")
                v_df = gr.Dataframe(interactive=False, wrap=True)
                v_pick = gr.Dropdown(label="Vehicle candidate rank", choices=[], info="the timeline and map below show this route as soon as you choose")
            with gr.Tab("3. Confirm → re-rank by travel time"):
                with gr.Row():
                    c_pick = gr.Dropdown(label="Rank of the sighting you confirm (tab 1)", choices=[], info="one you checked, e.g. in tab 4")
                    c_go = gr.Button("Confirm → re-rank")
                c_msg = gr.Markdown()
                c_df = gr.Dataframe(interactive=False)
                c_sel = gr.CheckboxGroup(label="Sightings on the timeline", choices=[], info="tick / untick, then press Redraw timeline")
                t_go = gr.Button("Redraw timeline")
            with gr.Tab("4. Supporting frames"):
                with gr.Row():
                    f_pick = gr.Dropdown(label="Sighting rank (tab 1)", choices=[], info="frames with the vehicle's box in green")
                    f_go = gr.Button("Show frames")
                f_info = gr.Markdown()
                f_gal = gr.Gallery(columns=3, height=300, label="First · largest box · last frame")
            with gr.Row():
                tl_plot = gr.Image(label="Timeline (synchronized time) · click to view full screen", type="numpy", format="png",
                                   interactive=False, buttons=["fullscreen", "download"], elem_classes="zoomable")
                map_plot = gr.Image(label="Map (camera positions from calibration) · click to view full screen", type="numpy", format="png",
                                    interactive=False, buttons=["fullscreen", "download"], elem_classes="zoomable")

    help_btn.click(help_toggle, help_open, [help_panel, help_open, help_btn])
    h_close.click(lambda: help_toggle(True), None, [help_panel, help_open, help_btn])
    h_topic.change(help_page, h_topic, [h_md, h_prev, h_next])
    h_prev.click(lambda t: help_step(t, -1), h_topic, h_topic)
    h_next.click(lambda t: help_step(t, 1), h_topic, h_topic)
    h_example.click(lambda: gr.update(value=EXAMPLE), None, q_pick)  # q_pick.change then loads the crop
    q_pick.change(pick_query, [q_pick], [q_img, src_state])
    q_img.upload(lambda: None, None, src_state)  # a user photo has no known camera / GT
    go.click(search, [q_img, src_state, exclude, topk, thr],
             [status, s_gal, s_df, v_gal, v_df, v_pick, c_pick, f_pick, res_state, tl_plot, map_plot, c_df, c_sel])
    v_pick.change(show_route, [v_pick, res_state], [tl_plot, map_plot])
    c_go.click(confirm, [c_pick, res_state], [c_df, c_sel, tl_plot, map_plot, res_state, c_msg])
    t_go.click(redraw, [c_sel, res_state], [tl_plot, map_plot])
    f_go.click(frames, [f_pick, res_state], [f_gal, f_info])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(server_name=args.host, server_port=args.port, share=args.share, js=ZOOM_JS, css=ZOOM_CSS)
