"""Render REPORT.md (+ figures as data URIs) into a self-contained HTML page: results/REPORT.html."""
import base64
import os
import re

import markdown

ROOT = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(ROOT, "REPORT.md"), encoding="utf-8").read()
# turn the markdown "<br>• " cell bullets into real line breaks (they are already HTML) and render
# Python-Markdown nests lists only with 4-space indents; the source uses 2-3 (fine on GitHub)
md = re.sub(r"(?m)^ {2,3}(?=[-*] |\d+\. )", "    ", md)
body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
# ```mermaid blocks -> <pre class="mermaid"> rendered client-side by mermaid.js (entities are decoded by the browser)
body = re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', r'<pre class="mermaid">\1</pre>', body, flags=re.S)

FIGS = [
    ("same_vehicle_18_cameras_S05.jpg", "The same vehicle (white RAV4) passing 18 cameras of S05, in synchronized-time order."),
    ("gt_box_padding_S02_c009_f150.jpg", "GT boxes (green) are about 2× larger than the tight YOLO (red) and SAM3.1 (blue) boxes. S02 c009, frame 150."),
    ("retrieval_clipreid_pt_c05_S05.jpg", "CLIP-ReID retrieval example (S05). Leftmost: query photo; the rest: top 5 found in other cameras. Green = correct, red = wrong."),
    ("retrieval_siglip2_reid_S05.jpg", "SigLIP2-ReID retrieval example (S05, same query). Training data undisclosed; reference only."),
    ("arch_a_demo_sheet.jpg", "Architecture A example run (arch_a_tracklet_search.py, recommended defaults). Query: vehicle 332 seen by c019; the rest: top 10 found in 5 other cameras."),
]
fig_html = ['<section id="figures"><h2>Figures</h2>']
for fn, cap in FIGS:
    b64 = base64.b64encode(open(os.path.join(ROOT, "results", "figures", fn), "rb").read()).decode()
    fig_html.append(f'<figure><img src="data:image/jpeg;base64,{b64}" alt="{cap}"><figcaption>{cap}</figcaption></figure>')
fig_html.append("</section>")
# place the figures right before section 7 (recommendations)
marker = re.search(r"<h2[^>]*>7\.", body)
body = body[: marker.start()] + "\n".join(fig_html) + body[marker.start():] if marker else body + "\n".join(fig_html)

CSS = """
:root {
  /* layout: one readable column; wide tables scroll inside their own box */
  --bg: #f6f7f5; --surface: #ffffff; --ink: #1d2523; --muted: #5b6763; --rule: #d9dfdc;
  --accent: #0f6e6a; --warn: #9a5b00;
  --font-display: "IBM Plex Sans KR", "Noto Sans KR", system-ui, sans-serif;
  --font-body: "Noto Sans KR", "IBM Plex Sans KR", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --bg: #121716; --surface: #192120; --ink: #e3e9e6; --muted: #9aa8a3; --rule: #2c3836; --accent: #5cc3bb; --warn: #e0a24a; color-scheme: dark; }
}
:root[data-theme="dark"] { --bg: #121716; --surface: #192120; --ink: #e3e9e6; --muted: #9aa8a3; --rule: #2c3836; --accent: #5cc3bb; --warn: #e0a24a; color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.7 var(--font-body); }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 80px; display: grid; gap: 4px; }
h1, h2, h3 { font-family: var(--font-display); line-height: 1.3; text-wrap: balance; margin: 1.6em 0 0.4em; }
h1 { font-size: 1.9rem; margin-top: 0.2em; color: var(--accent); }
h2 { font-size: 1.4rem; padding-top: 0.6em; border-top: 2px solid var(--rule); }
h3 { font-size: 1.12rem; color: var(--accent); }
p, li { max-width: 72ch; }
a { color: var(--accent); }
hr { border: 0; border-top: 1px solid var(--rule); margin: 1.5em 0; }
code { font-family: var(--font-mono); font-size: 0.86em; background: var(--surface); border: 1px solid var(--rule); border-radius: 4px; padding: 0.05em 0.35em; }
pre.mermaid { background: var(--surface); text-align: center; }
pre { overflow-x: auto; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 14px 16px; font-size: 0.85rem; line-height: 1.55; }
pre code { border: 0; padding: 0; background: none; }
table { display: block; overflow-x: auto; border-collapse: collapse; margin: 0.6em 0 1em; font-size: 0.9rem; font-variant-numeric: tabular-nums; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; }
th, td { padding: 8px 12px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
figure { margin: 1em 0 1.6em; display: grid; gap: 6px; }
figure img { max-width: 100%; border-radius: 6px; border: 1px solid var(--rule); }
figcaption { color: var(--muted); font-size: 0.9rem; }
strong { color: var(--ink); }
"""
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CityFlowV2 Vehicle Re-ID Experiment Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans+KR:wght@500;600;700&family=Noto+Sans+KR:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body><main>
{body}
</main>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"></script>
<script>
  const dark = document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && window.matchMedia("(prefers-color-scheme: dark)").matches);
  mermaid.initialize({{ startOnLoad: true, theme: dark ? "dark" : "neutral", flowchart: {{ htmlLabels: true }} }});
</script>
</body></html>
"""
out = os.path.join(ROOT, "results", "REPORT.html")
open(out, "w", encoding="utf-8").write(html)
print(out, f"{len(html) / 1e6:.2f} MB")
