"""The page for the cross-check of the sample labels by a person (README, Section 6) -> crosscheck.html. CPU only.

A self-contained HTML file (no network, no external script) that shows the 60 cases in the order of
results/crosscheck_order.csv with their images (results/cases/<case id>.jpg, referenced relative to the page), WITHOUT the
sample labels, lets the person fill the fields of the label sheet (labels.py), keeps the entries in the browser
(localStorage), and exports the sheet as CSV with the columns of results/labels_human.csv. Only complete cases are exported
with labels; the note of a case is exported in any case; the derived fields (same side, primary cause) are left empty and
computed by agreement.py.

  uv run python crosscheck_page.py      # then open crosscheck.html in a browser (from this directory)
"""
import csv
import html
import json
import os

import common
import labels

PAGE = os.path.join(common.EXP, "crosscheck.html")

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Cross-check of the sample labels</title>
<style>
 body { font: 14px/1.4 system-ui, sans-serif; margin: 0; color: #0b0b0b; background: #fcfcfb; }
 header { padding: 10px 16px; border-bottom: 1px solid #e4e3df; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
 header h1 { font-size: 17px; margin: 0; }
 main { display: grid; grid-template-columns: minmax(0, 1fr) 430px; gap: 16px; padding: 12px 16px; }
 img { max-width: 100%; border: 1px solid #e4e3df; }
 fieldset { border: 1px solid #e4e3df; margin: 0 0 8px; padding: 4px 8px; }
 legend { font-weight: 600; font-size: 13px; }
 label { margin-right: 10px; white-space: nowrap; }
 .done { color: #1b8c48; } .todo { color: #9a9993; } .part { color: #d62728; }
 button { font: inherit; padding: 4px 10px; }
 #nav { display: flex; gap: 4px; flex-wrap: wrap; margin: 8px 0; }
 #nav a { padding: 1px 5px; border: 1px solid #e4e3df; text-decoration: none; font-size: 12px; }
 #nav a.cur { border-color: #0b0b0b; }
 details { margin: 8px 0; } textarea { width: 100%; }
 .msg { font-weight: 600; }
</style>
</head>
<body>
<header>
 <h1>Cross-check of the sample labels</h1>
 <span id="pos"></span>
 <button id="prev">&larr; previous</button><button id="next">next &rarr;</button>
 <button id="export">Export CSV</button>
 <label>Import CSV <input type="file" id="import" accept=".csv"></label>
 <span id="msg" class="msg"></span>
</header>
<main>
 <div>
  <div id="nav"></div>
  <a id="imglink" target="_blank"><img id="img" alt="case image"></a>
  <details open><summary>How to label</summary>
   <p>Label the cases in the order shown, starting with case 1, and stop after any number of cases: the first n cases are a
   random subset of the sample for every n. Judge each case from its image alone. A = the query vehicle, B = the vehicle of
   the wrong top-1 sighting, C = the best-ranked correct sighting. The entries are kept in this browser; <b>Export CSV</b>
   writes the sheet (save it as <code>results/labels_human.csv</code>), and <b>Import CSV</b> restores entries from such a file.
   Only complete cases are exported with labels; notes are exported for every case.</p>
   <dl>__DEFINITIONS__</dl>
  </details>
 </div>
 <form id="form" autocomplete="off"></form>
</main>
<script>
const CASES = __CASES__;
const FIELDS = __FIELDS__;
const COLUMNS = __COLUMNS__;
const KEY = "failure-analysis-crosscheck-v1";
let store = JSON.parse(localStorage.getItem(KEY) || "{}");
let cur = 0;
const save = () => localStorage.setItem(KEY, JSON.stringify(store));
const entry = id => (store[id] = store[id] || {});
const filled = id => FIELDS.filter(f => (store[id] || {})[f.name]).length;
const complete = id => filled(id) === FIELDS.length;

function render() {
  const c = CASES[cur];
  document.getElementById("pos").textContent = `case ${cur + 1} of ${CASES.length}: ${c.case_id}`;
  document.getElementById("img").src = c.image;
  document.getElementById("imglink").href = c.image;
  const nav = document.getElementById("nav");
  nav.innerHTML = "";
  CASES.forEach((k, i) => {
    const a = document.createElement("a");
    a.href = "#"; a.textContent = i + 1;
    a.className = (i === cur ? "cur " : "") + (complete(k.case_id) ? "done" : filled(k.case_id) ? "part" : "todo");
    a.title = k.case_id;
    a.onclick = e => { e.preventDefault(); cur = i; render(); };
    nav.appendChild(a);
  });
  const form = document.getElementById("form");
  form.innerHTML = "";
  const e = entry(c.case_id);
  for (const f of FIELDS) {
    const fs = document.createElement("fieldset");
    const lg = document.createElement("legend");
    lg.textContent = f.question; fs.appendChild(lg);
    for (const v of f.values) {
      const l = document.createElement("label");
      const r = document.createElement("input");
      r.type = "radio"; r.name = f.name; r.value = v; r.checked = e[f.name] === v;
      r.onchange = () => { e[f.name] = v; save(); renderNav(); };
      l.appendChild(r); l.append(" " + v); fs.appendChild(l);
    }
    form.appendChild(fs);
  }
  const fs = document.createElement("fieldset");
  fs.innerHTML = "<legend>Note (free text)</legend>";
  const t = document.createElement("textarea");
  t.rows = 3; t.value = e.note || "";
  t.oninput = () => { e.note = t.value; save(); };
  fs.appendChild(t); form.appendChild(fs);
}
function renderNav() {
  document.querySelectorAll("#nav a").forEach((a, i) => {
    const id = CASES[i].case_id;
    a.className = (i === cur ? "cur " : "") + (complete(id) ? "done" : filled(id) ? "part" : "todo");
  });
}
function csvCell(v) {
  v = v == null ? "" : String(v);
  return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
}
function exportCsv() {
  const lines = [COLUMNS.join(",")];
  const partial = [];
  for (const c of CASES) {
    const e = store[c.case_id] || {};
    const ok = complete(c.case_id);
    if (!ok && filled(c.case_id)) partial.push(c.case_id);
    lines.push(COLUMNS.map(k => csvCell(k in c.ids ? c.ids[k] : k === "note" || ok ? (e[k] || "") : "")).join(","));
  }
  const blob = new Blob([lines.join("\r\n") + "\r\n"], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "labels_human.csv"; a.click();
  const n = CASES.filter(c => complete(c.case_id)).length;
  document.getElementById("msg").textContent = `exported ${n} complete cases` +
    (partial.length ? `; incomplete and exported without labels (notes kept): ${partial.join(", ")}` : "");
}
function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) { if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += ch; }
    else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && text[i + 1] === "\n") i++; row.push(cell); rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows.filter(r => r.length > 1 || r[0]);
}
function importCsv(file) {
  file.text().then(text => {
    const rows = parseCsv(text.replace(/^﻿/, ""));
    const head = rows.shift();
    if (head.join(",") !== COLUMNS.join(",")) { document.getElementById("msg").textContent = "import refused: other columns"; return; }
    const ids = new Set(CASES.map(c => c.case_id));
    const refuse = m => { document.getElementById("msg").textContent = "import refused: " + m; };
    const parsed = rows.map(r => Object.fromEntries(head.map((k, i) => [k, r[i] || ""])));
    for (const d of parsed) {  // check every row before anything is stored
      if (!ids.has(d.case_id)) return refuse(`unknown case ${d.case_id}`);
      for (const f of FIELDS) if (d[f.name] && !f.values.includes(d[f.name])) return refuse(`${d.case_id} ${f.name} = ${d[f.name]}`);
    }
    let n = 0;
    for (const d of parsed) {
      const e = entry(d.case_id);
      for (const f of FIELDS) if (d[f.name]) e[f.name] = d[f.name];
      if (d.note) e.note = d.note;
      if (FIELDS.some(f => d[f.name])) n++;
    }
    save(); render();
    document.getElementById("msg").textContent = `imported entries of ${n} cases`;
  });
}
document.getElementById("prev").onclick = () => { if (cur > 0) { cur--; render(); } };
document.getElementById("next").onclick = () => { if (cur < CASES.length - 1) { cur++; render(); } };
document.getElementById("export").onclick = exportCsv;
document.getElementById("import").onchange = ev => { if (ev.target.files[0]) importCsv(ev.target.files[0]); };
render();
</script>
</body>
</html>
"""


def main():
    order = [r["case_id"] for r in csv.DictReader(open(os.path.join(common.OUT, "crosscheck_order.csv")))]
    blank = {r["case_id"]: r for r in labels.read_sheet(os.path.join(common.OUT, "labels_human.csv"))}
    if [r for r in order if r not in blank] or len(order) != len(blank):
        raise SystemExit("results/labels_human.csv and results/crosscheck_order.csv hold different cases")
    for r in blank.values():
        if not labels.is_blank(r):
            raise SystemExit(f"results/labels_human.csv is not blank (case {r['case_id']}); the page is built from the blank sheet")
    cases = []
    for c in order:
        img = os.path.join("results", "cases", f"{c}.jpg")
        if not os.path.isfile(os.path.join(common.EXP, img)):
            raise SystemExit(f"{img} is missing; run case_images.py")
        cases.append(dict(case_id=c, image=img, ids={k: blank[c][k] for k in labels.ID_COLUMNS}))
    fields = [dict(name=n, values=list(v), question=q) for n, v, q in labels.FIELDS]
    defs = "".join(f"<dt><b>{html.escape(k)}</b></dt><dd>{html.escape(v)}</dd>" for k, v in labels.DEFINITIONS)
    page = (TEMPLATE.replace("__CASES__", json.dumps(cases)).replace("__FIELDS__", json.dumps(fields))
            .replace("__COLUMNS__", json.dumps(list(labels.COLUMNS))).replace("__DEFINITIONS__", defs))
    with open(PAGE, "w") as f:
        f.write(page)
    print("saved", PAGE, f"({len(cases)} cases)")


if __name__ == "__main__":
    main()
