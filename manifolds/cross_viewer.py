"""Interactive 3D viewer for the weekday / mod-7 shared-manifold experiment.

Like viewer.py, but weekdays and mod7 prompts live in the same 3D basis, for every
captured condition (ouro|standard x prompt|answer) in one offline HTML page.

  extract  (needs *_acts.npy)  Per depth, fit three 3D bases from the answer centroids
                               (weekday PCs, mod7 PCs, joint PCs of both rings), project
                               every prompt of both tasks, and save
                               <model>/<position>/analysis/view_points.json (small).
                               Then renders the page.
  render   (no activations)    Rebuild results_cross/viewer.html from view_points.json.

Each task is centered on its own centroid mean, so the 3D view shows ring shape and
orientation, not the offset between the two clouds. The cyclic map used for coloring
(weekday k <-> residue (r*k + s) mod 7) is the best dihedral map in the 6D weekday
basis, as in cross_manifold.py analyze.

    python manifolds/cross_viewer.py extract            # on the pod, after capture
    python manifolds/cross_viewer.py render             # locally, after pulling JSON
"""

from __future__ import annotations

import argparse
import base64
import json
from html import escape
from pathlib import Path

import numpy as np

import cross_manifold as cm

HERE = Path(__file__).resolve().parent
N = cm.N
BASES = ("weekday", "mod7", "joint")


def load_task(directory, task):
    payload = json.loads((directory / f"{task}_labels.json").read_text())
    labels = payload["labels"]
    return {
        "acts": np.load(directory / f"{task}_acts.npy", mmap_mode="r"),
        "prompts": payload["prompts"],
        "y": np.array([row["answer"] for row in labels]),
        "hops": np.array([row["hops"] for row in labels]),
        "correct": np.array([int(row["correct"]) if "correct" in row else -1 for row in labels]),
    }


def best_map(Xw, yw, Xm, ym):
    """Best dihedral map in the 6D weekday basis, or None if a class is empty."""
    Cw, Cm = cm.class_means(Xw, yw, N), cm.class_means(Xm, ym, N)
    if Cw is None or Cm is None:
        return None
    W, M = cm.centered(Cw), cm.centered(Cm)
    a = cm.alignment(W, M, cm.basis(W, 6))
    return [int(a["r"]), int(a["s"]), round(float(a["score"]), 4), round(float(a["p"]), 4)]


def encode(coords):
    """Quantize [D, N, 3] per depth to int16; return base64 and per-depth scales."""
    scale = np.abs(coords).reshape(len(coords), -1).max(1) / 32767
    scale[scale == 0] = 1
    q = np.round(coords / scale[:, None, None]).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii"), [float(s) for s in scale]


def extract_condition(directory):
    meta = json.loads((directory / "meta.json").read_text())
    w, m = load_task(directory, "weekdays"), load_task(directory, "mod7")
    depths = len(meta["depth_names"])
    coords = {b: np.zeros((depths, len(w["y"]) + len(m["y"]), 3), np.float32) for b in BASES}
    maps, maps_correct, captured = [], [], []
    has_correct = (w["correct"] >= 0).all() and (m["correct"] >= 0).all()
    for d in range(depths):
        Xw = np.asarray(w["acts"][d], dtype=np.float64)
        Xm = np.asarray(m["acts"][d], dtype=np.float64)
        Cw, Cm = cm.class_means(Xw, w["y"], N), cm.class_means(Xm, m["y"], N)
        W, M = cm.centered(Cw), cm.centered(Cm)
        rms = lambda C: np.sqrt(np.mean(np.sum(C**2, 1)))
        U = {
            "weekday": cm.basis(W, 3),
            "mod7": cm.basis(M, 3),
            "joint": cm.basis(np.vstack([W / rms(W), M / rms(M)]), 3),
        }
        Pw, Pm = Xw - Cw.mean(0), Xm - Cm.mean(0)
        caps = {}
        for b in BASES:
            coords[b][d] = np.vstack([Pw @ U[b].T, Pm @ U[b].T])
            caps[b] = [round(cm.captured(W, U[b]), 4), round(cm.captured(M, U[b]), 4)]
        captured.append(caps)
        maps.append(best_map(Xw, w["y"], Xm, m["y"]))
        if has_correct:
            kw, km = w["correct"] == 1, m["correct"] == 1
            maps_correct.append(best_map(Xw[kw], w["y"][kw], Xm[km], m["y"][km]))
        print(f"  {meta['depth_names'][d]}: map {maps[-1]}", flush=True)
    points = {}
    for b in BASES:
        data, scale = encode(coords[b])
        points[b] = {"data": data, "scale": scale}
    view = {
        "model": meta["model"],
        "position": meta["position"],
        "depth_names": meta["depth_names"],
        "blocks": meta["block_numbers"],
        "accuracy": meta.get("accuracy", {}),
        "task": [0] * len(w["y"]) + [1] * len(m["y"]),
        "label": np.concatenate([w["y"], m["y"]]).tolist(),
        "hops": np.concatenate([w["hops"], m["hops"]]).tolist(),
        "correct": np.concatenate([w["correct"], m["correct"]]).tolist(),
        "prompts": list(w["prompts"]) + list(m["prompts"]),
        "points": points,
        "maps": maps,
        "maps_correct": maps_correct if has_correct else None,
        "captured": captured,
    }
    out = directory / "analysis"
    out.mkdir(exist_ok=True)
    (out / "view_points.json").write_text(json.dumps(view))
    print(f"Saved {out / 'view_points.json'}")


def conditions(root, only, pattern):
    found = sorted(p.parent for p in root.glob(pattern))
    found = [p if (p / "meta.json").exists() else p.parent for p in found]
    if only:
        found = [d for d in found if f"{d.parent.name}/{d.name}" in only]
    return found


def render(root, only, html):
    views = []
    for directory in conditions(root, only, "*/*/analysis/view_points.json"):
        views.append(json.loads((directory / "analysis" / "view_points.json").read_text()))
    if not views:
        raise SystemExit(f"No view_points.json under {root}. Run extract first (needs activations).")
    order = {"ouro": 0, "standard": 1, "prompt": 0, "answer": 1}
    views.sort(key=lambda v: (order.get(v["model"], 9), order.get(v["position"], 9)))
    try:
        from plotly.offline import get_plotlyjs

        plotly_tag = f"<script>{get_plotlyjs()}</script>"
    except ImportError:
        plotly_tag = '<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>'
    data = json.dumps(views, separators=(",", ":")).replace("<", "\\u003c")
    names = {"ouro": "Ouro-2.6B (4 loops)", "standard": "Qwen3-4B-Base"}
    options = "".join(
        f'<option value="{i}">{escape(names.get(v["model"], v["model"]))} / {escape(v["position"])} token</option>'
        for i, v in enumerate(views)
    )
    page = PAGE.replace("__PLOTLY__", plotly_tag).replace("__OPTIONS__", options)
    html.write_text(page.replace("__DATA__", data), encoding="utf-8")
    print(f"Saved interactive viewer to {html} ({html.stat().st_size / 1e6:.1f} MB)")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weekday / mod-7 viewer</title>
<meta name="claude:viewport-fit-sides" content="cover">
__PLOTLY__
<style>
/* Layout: sticky control bar over a full-height 3D plot. */
:root { --bg: #fbfbfd; --fg: #1d2330; --muted: #5a6275; --line: #dde1ea; --grid: #d5d9e3; --panel: #ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #12151c; --fg: #e6e9f0; --muted: #9aa2b4; --line: #2a303c; --grid: #343b49; --panel: #181c25; color-scheme: dark } }
:root[data-theme="dark"] { --bg: #12151c; --fg: #e6e9f0; --muted: #9aa2b4; --line: #2a303c; --grid: #343b49; --panel: #181c25; color-scheme: dark }
body { margin: 0; font: 14px system-ui, sans-serif; background: var(--bg); color: var(--fg); }
#bar, #info, #legend { padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
#bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 10; display: flex; flex-wrap: wrap;
  align-items: center; gap: 10px 18px; padding-block: 10px; background: var(--panel);
  border-bottom: 1px solid var(--line); }
#bar label { display: flex; align-items: center; gap: 6px; }
select, button { font: inherit; padding: 4px; max-width: 100%; }
#loop, #layer { width: min(220px, 40vw); }
.val { min-width: 5.5em; color: var(--muted); font-variant-numeric: tabular-nums; }
#info { padding-block: 6px; color: var(--muted); border-bottom: 1px solid var(--line); }
#legend { display: flex; flex-wrap: wrap; gap: 4px 14px; padding-block: 6px; }
#legend span { display: inline-flex; align-items: center; gap: 5px; }
#legend i { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
#plot { width: 100%; }
</style>
</head>
<body>
<div id="bar">
  <label>Condition <select id="cond">__OPTIONS__</select></label>
  <label>Basis <select id="basis">
    <option value="0">weekday centroid PCs</option>
    <option value="1">mod7 centroid PCs</option>
    <option value="2">joint PCs (both rings, scale-matched)</option>
  </select></label>
  <label>Color <select id="color">
    <option value="cycle">cycle position (best map)</option>
    <option value="label">own label (Mon=0, residue)</option>
    <option value="task">task</option>
    <option value="hops">hops / operations</option>
    <option value="correct">correct</option>
  </select></label>
  <label id="loopWrap">Loop <input id="loop" type="range" min="0" value="0"><span id="loopVal" class="val"></span></label>
  <label><span id="layerName">Layer</span> <input id="layer" type="range" min="0" value="0"><span id="layerVal" class="val"></span></label>
  <button id="play">Play</button>
  <label><input id="showW" type="checkbox" checked>weekdays</label>
  <label><input id="showM" type="checkbox" checked>mod7</label>
  <label><input id="points" type="checkbox" checked>prompts</label>
  <label><input id="rings" type="checkbox" checked>centroid rings</label>
  <label><input id="pairs" type="checkbox" checked>matched pairs</label>
  <label title="Fit the axes to the centroid rings (prompts outside are clipped)"><input id="fit" type="checkbox" checked>zoom to rings</label>
  <label title="Scale each task so its centroid ring has unit RMS"><input id="equal" type="checkbox" checked>equalize ring sizes</label>
  <label><input id="correct" type="checkbox">correct only</label>
</div>
<div id="info"></div>
<div id="legend"></div>
<div id="plot"></div>
<script>
const VIEWS = __DATA__;
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const BASIS_NAMES = ["weekday", "mod7", "joint"];
const CYCLE = ["#e6194b", "#f58231", "#d4b000", "#3cb44b", "#22a6b3", "#4363d8", "#911eb4"];
const TASK = ["#e07b00", "#1f5fbf"];
const $ = id => document.getElementById(id);
const decoded = new Map();

function coords(ci, bi) {
  const key = ci + ":" + bi;
  if (!decoded.has(key)) {
    const v = VIEWS[ci], p = v.points[BASIS_NAMES[bi]];
    const bytes = Uint8Array.from(atob(p.data), c => c.charCodeAt(0));
    const q = new Int16Array(bytes.buffer), n = v.task.length, out = new Float32Array(q.length);
    for (let d = 0; d < v.depth_names.length; d++)
      for (let i = d * n * 3; i < (d + 1) * n * 3; i++) out[i] = q[i] * p.scale[d];
    decoded.set(key, out);
  }
  return decoded.get(key);
}

function viridis(t) {
  const s = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const x = Math.min(Math.max(t, 0), 1) * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i;
  return "rgb(" + s[i].map((a, j) => Math.round(a + f * (s[i + 1][j] - a))).join(",") + ")";
}

function state() {
  const ci = +$("cond").value, v = VIEWS[ci];
  const d = depthIndex(v);
  const correctOnly = $("correct").checked && v.maps_correct;
  const map = (correctOnly ? v.maps_correct[d] : v.maps[d]) || v.maps[d];
  return { ci, v, d, bi: +$("basis").value, color: $("color").value, correctOnly, map };
}

function render() {
  const s = state(), v = s.v, n = v.task.length, X = coords(s.ci, s.bi), off = s.d * n * 3;
  const [r, sh] = s.map;
  const cyc = (t, k) => t === 0 ? ((r * k + sh) % 7 + 7) % 7 : k;
  const keep = i => !s.correctOnly || v.correct[i] === 1;
  // centroids from the projected prompts (projection is linear, so this is exact)
  const C = [0, 1].map(() => Array.from({ length: 7 }, () => [0, 0, 0, 0]));
  for (let i = 0; i < n; i++) if (keep(i)) {
    const c = C[v.task[i]][v.label[i]];
    for (let j = 0; j < 3; j++) c[j] += X[off + i * 3 + j];
    c[3]++;
  }
  const cent = C.map(task => task.map(c => c[3] ? [c[0] / c[3], c[1] / c[3], c[2] / c[3]] : [NaN, NaN, NaN]));
  const factor = [0, 1].map(t => {
    if (!$("equal").checked) return 1;
    const pts = cent[t].filter(p => !isNaN(p[0]));
    const mu = [0, 1, 2].map(j => pts.reduce((a, p) => a + p[j], 0) / pts.length);
    const ms = pts.reduce((a, p) => a + p.reduce((b, x, j) => b + (x - mu[j]) ** 2, 0), 0) / pts.length;
    return ms > 0 ? 1 / Math.sqrt(ms) : 1;
  });
  const colorOf = i => {
    const t = v.task[i];
    switch (s.color) {
      case "cycle": return CYCLE[cyc(t, v.label[i])];
      case "label": return CYCLE[v.label[i]];
      case "task": return TASK[t];
      case "hops": return viridis(v.hops[i] / 8);
      case "correct": return v.correct[i] === 1 ? "#2ca02c" : v.correct[i] === 0 ? "#d62728" : "#999";
    }
  };
  const traces = [];
  const names = ["weekday prompts", "mod7 prompts"], symbols = ["circle", "diamond"];
  const shown = [$("showW").checked, $("showM").checked];
  for (const t of [0, 1]) {
    const x = [], y = [], z = [], c = [], h = [];
    if ($("points").checked && shown[t]) for (let i = 0; i < n; i++) if (v.task[i] === t && keep(i)) {
      x.push(X[off + i * 3] * factor[t]); y.push(X[off + i * 3 + 1] * factor[t]); z.push(X[off + i * 3 + 2] * factor[t]);
      c.push(colorOf(i));
      const ans = t === 0 ? DAYS[v.label[i]] : "residue " + v.label[i];
      const ok = v.correct[i] === 1 ? "correct" : v.correct[i] === 0 ? "wrong" : "";
      h.push(v.prompts[i].replace(/&/g, "&amp;").replace(/</g, "&lt;") + "<br>answer " + ans + " | hops " + v.hops[i] + (ok ? " | " + ok : ""));
    }
    traces.push({ type: "scatter3d", mode: "markers", name: names[t], x, y, z, hovertext: h, hoverinfo: "text",
      marker: { size: 2.5, color: c, opacity: 0.45, symbol: symbols[t] } });
  }
  for (const t of [0, 1]) {
    const ring = [0, 1, 2, 3, 4, 5, 6, 0].map(k => cent[t][k].map(x => x * factor[t]));
    const labels = [0, 1, 2, 3, 4, 5, 6].map(k => t === 0 ? DAYS[k] : String(k));
    const colors = [0, 1, 2, 3, 4, 5, 6].map(k =>
      s.color === "cycle" ? CYCLE[cyc(t, k)] : s.color === "label" ? CYCLE[k] : TASK[t]);
    const on = $("rings").checked && shown[t];
    traces.push({ type: "scatter3d", mode: "lines+markers+text", name: (t ? "mod7" : "weekday") + " centroids",
      x: on ? ring.map(p => p[0]) : [], y: on ? ring.map(p => p[1]) : [], z: on ? ring.map(p => p[2]) : [],
      text: labels.concat([""]), textfont: { color: TASK[t], size: 13 }, hoverinfo: "text",
      line: { color: TASK[t], width: 6 },
      marker: { size: 8, color: colors.concat([colors[0]]), symbol: symbols[t], line: { color: getComputedStyle(document.documentElement).getPropertyValue("--fg").trim(), width: 1 } } });
  }
  const px = [], py = [], pz = [];
  if ($("pairs").checked && $("rings").checked && shown[0] && shown[1]) for (let k = 0; k < 7; k++) {
    const a = cent[0][k].map(x => x * factor[0]), b = cent[1][cyc(0, k)].map(x => x * factor[1]);
    px.push(a[0], b[0], null); py.push(a[1], b[1], null); pz.push(a[2], b[2], null);
  }
  traces.push({ type: "scatter3d", mode: "lines", name: "matched pairs", x: px, y: py, z: pz,
    hoverinfo: "skip", line: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted").trim(), width: 3, dash: "dash" } });

  // Zoom: axis ranges from the shown rings, aspect ratio kept true to the data.
  const ringPts = [0, 1].filter(t => shown[t]).flatMap(t => cent[t].filter(p => !isNaN(p[0])).map(p => p.map(x => x * factor[t])));
  let ranges = null;
  if ($("fit").checked && ringPts.length) {
    ranges = [0, 1, 2].map(j => {
      const lo = Math.min(...ringPts.map(p => p[j])), hi = Math.max(...ringPts.map(p => p[j]));
      const mid = (lo + hi) / 2, half = Math.max((hi - lo) / 2, 1e-9) * 1.5;
      return [mid - half, mid + half];
    });
    const span = Math.max(...ranges.map(r => r[1] - r[0]));
    ranges = ranges.map(r => { const mid = (r[0] + r[1]) / 2, half = Math.max((r[1] - r[0]) / 2, span * 0.15); return [mid - half, mid + half]; });
  }
  const css = getComputedStyle(document.documentElement), fg = css.getPropertyValue("--fg").trim(), grid = css.getPropertyValue("--grid").trim();
  const ax = k => Object.assign({ title: BASIS_NAMES[s.bi] + " PC" + (k + 1), zeroline: false, gridcolor: grid, color: fg },
    ranges ? { range: ranges[k], autorange: false } : { autorange: true });
  const span = ranges ? Math.max(...ranges.map(r => r[1] - r[0])) : 1;
  Plotly.react("plot", traces, {
    uirevision: "keep", margin: { l: 0, r: 0, t: 10, b: 0 },
    paper_bgcolor: "rgba(0,0,0,0)", font: { color: fg },
    legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)" },
    scene: Object.assign({ xaxis: ax(0), yaxis: ax(1), zaxis: ax(2), uirevision: "keep" }, ranges
      ? { aspectmode: "manual", aspectratio: { x: (ranges[0][1] - ranges[0][0]) / span, y: (ranges[1][1] - ranges[1][0]) / span, z: (ranges[2][1] - ranges[2][0]) / span } }
      : { aspectmode: "data" }),
  }, { displaylogo: false, responsive: true });

  const cap = v.captured[s.d][BASIS_NAMES[s.bi]];
  const mapText = "k&rarr;" + (r < 0 ? "-" : "") + "k" + (sh ? "+" + sh : "");
  $("info").innerHTML = "<b>" + v.depth_names[s.d] + "</b> (block " + v.blocks[s.d] + ") &nbsp;|&nbsp; best map " +
    mapText + " (cos " + s.map[2].toFixed(2) + ", p=" + s.map[3].toFixed(3) + (s.correctOnly ? ", correct only" : "") +
    ") &nbsp;|&nbsp; centroid variance in this 3D basis: weekdays " + (100 * cap[0]).toFixed(0) +
    "%, mod7 " + (100 * cap[1]).toFixed(0) + "%" + ($("equal").checked ? " &nbsp;|&nbsp; ring sizes equalized" : "");
  legend(s, cyc);
}

function legend(s, cyc) {
  let items = [];
  if (s.color === "cycle") items = [0, 1, 2, 3, 4, 5, 6].map(j => {
    const k = [0, 1, 2, 3, 4, 5, 6].find(k => cyc(0, k) === j);
    return [CYCLE[j], DAYS[k] + " &harr; " + j];
  });
  else if (s.color === "label") items = [0, 1, 2, 3, 4, 5, 6].map(k => [CYCLE[k], DAYS[k] + " / " + k]);
  else if (s.color === "task") items = [[TASK[0], "weekdays (circles)"], [TASK[1], "mod7 (diamonds)"]];
  else if (s.color === "hops") items = [0, 1, 2, 4, 8].map(h => [viridis(h / 8), h + " hops"]);
  else items = [["#2ca02c", "correct"], ["#d62728", "wrong"], ["#999", "not scored (answer token)"]];
  $("legend").innerHTML = items.map(([c, t]) => "<span><i style='background:" + c + "'></i>" + t + "</span>").join("");
}

// Ouro depths are "Loop L, block B": one slider per axis. Other models: one layer slider.
function grid(v) {
  if (!v._grid) {
    const m = v.depth_names.map(n => /^Loop (\d+), block (\d+)$/.exec(n));
    if (m.every(Boolean)) {
      const loops = [...new Set(m.map(x => +x[1]))].sort((a, b) => a - b);
      const blocks = [...new Set(m.map(x => +x[2]))].sort((a, b) => a - b);
      const index = new Map(m.map((x, d) => [+x[1] + "," + +x[2], d]));
      v._grid = { looped: true, loops, blocks, at: (li, bi) => index.get(loops[li] + "," + blocks[bi]) };
    } else {
      v._grid = { looped: false, loops: [1], blocks: v.depth_names.map((_, d) => d), at: (li, bi) => bi };
    }
  }
  return v._grid;
}
function depthIndex(v) {
  const g = grid(v), li = +$("loop").value, bi = +$("layer").value, d = g.at(li, bi);
  $("loopVal").textContent = g.looped ? g.loops[li] + " / " + g.loops[g.loops.length - 1] : "";
  $("layerVal").textContent = g.looped ? "block " + g.blocks[bi] : (bi + 1) + " / " + g.blocks.length;
  return d === undefined ? v.depth_names.length - 1 : d;
}
function setCondition() {
  const v = VIEWS[+$("cond").value], g = grid(v), loop = $("loop"), layer = $("layer");
  const atEnd = +loop.value >= +loop.max && +layer.value >= +layer.max;
  loop.max = g.loops.length - 1; layer.max = g.blocks.length - 1;
  if (atEnd || +loop.value > +loop.max) loop.value = loop.max;
  if (atEnd || +layer.value > +layer.max) layer.value = layer.max;
  $("loopWrap").hidden = !g.looped;
  $("layerName").textContent = g.looped ? "Block" : "Layer";
  $("correct").disabled = !v.maps_correct;
  if (!v.maps_correct) $("correct").checked = false;
  render();
}

let timer = null;
$("play").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "Play"; return; }
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    const loop = $("loop"), layer = $("layer");
    if (+layer.value < +layer.max) layer.value = +layer.value + 1;
    else { layer.value = 0; loop.value = +loop.value >= +loop.max ? 0 : +loop.value + 1; }
    render();
  }, 400);
};
$("cond").onchange = setCondition;
for (const id of ["basis", "color", "loop", "layer", "showW", "showM", "points", "rings", "pairs", "fit", "equal", "correct"])
  $(id).addEventListener("input", render);
function resize() {
  $("plot").style.height = Math.max(480, innerHeight - $("bar").offsetHeight - $("info").offsetHeight - $("legend").offsetHeight) + "px";
  Plotly.Plots.resize("plot");
}
$("loop").max = $("loop").value = 99;
$("layer").max = $("layer").value = 999;
setCondition();
addEventListener("resize", resize);
resize();
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "render"))
    parser.add_argument("--output", type=Path, default=cm.DEFAULT_OUTPUT, help="results_cross directory.")
    parser.add_argument("--only", nargs="+", help="Conditions like ouro/prompt standard/answer.")
    parser.add_argument("--html", type=Path, help="Default: <output>/viewer.html")
    args = parser.parse_args(argv)
    root = args.output.resolve()
    html = (args.html or root / "viewer.html").resolve()
    if not html.is_relative_to(HERE):
        parser.error("Outputs must stay inside manifolds/.")
    if args.command == "extract":
        found = conditions(root, args.only, "*/*/weekdays_acts.npy")
        if not found:
            raise SystemExit(f"No activations under {root}. Run cross_manifold.py capture first.")
        for directory in found:
            print(f"== {directory.parent.name}/{directory.name}")
            extract_condition(directory)
    render(root, args.only, html)


if __name__ == "__main__":
    main()
