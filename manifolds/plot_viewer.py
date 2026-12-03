"""Build an offline interactive dashboard from a whole results directory.

Usage: python manifolds/plot_viewer.py manifolds/results_answer
No model, GPU, raw activations, or analysis rerun is needed to open saved metrics.
"""

import argparse
import base64
from contextlib import contextmanager
import json
import mimetypes
import os
from pathlib import Path
import tempfile
from urllib.parse import quote


def load_results(root, output, *, embed_images=False):
    """Keep incompatible examples/conditions separate; never infer missing depths."""
    runs, images = [], []
    for path in sorted(root.rglob("evolution_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "geometry" not in data or "depth_names" not in data:
                raise ValueError("missing evolution geometry or depth names")
            if not isinstance(data["geometry"], dict) or not data["geometry"].get("per_depth"):
                raise ValueError("empty evolution trajectory")
            if len(data["depth_names"]) != len(data["geometry"]["per_depth"]):
                raise ValueError("depth names do not match geometry checkpoints")
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
        relative = path.relative_to(root).as_posix()
        info = data.get("comparison", {})
        task = "age" if data.get("task") == "age2" else data.get("task", path.parent.name)
        data["task"] = task
        # Older endpoint-only files without fingerprints can be viewed individually.
        group = [
            task,
            data.get("seed"),
            info.get("prompt_format"),
            info.get("with_answer", data.get("with_answer", False)),
            info.get("examples_sha256", relative),
        ]
        inferred_role = next(
            (part for part in path.parts if part in {"ouro", "huginn", "standard", "inkling"}),
            "unknown",
        )
        role = info.get("model", inferred_role)
        checkpoint = info.get("checkpoint", role)
        runs.append({
            "id": relative,
            "group": json.dumps(group, separators=(",", ":")),
            "role": role,
            "label": f"{role} ({checkpoint})",
            "data": data,
        })
    roles = {"standard": 0, "ouro": 1, "huginn": 2, "inkling": 3}
    runs.sort(key=lambda run: (run["data"]["task"], roles.get(run["role"], 3), run["id"]))
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".png", ".gif", ".jpg", ".jpeg", ".svg"}:
            continue
        if embed_images:
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            source = f"data:{mime};base64,{encoded}"
        else:
            # relpath also supports an HTML output outside the results directory.
            try:
                relative_image = Path(os.path.relpath(path, output.parent)).as_posix()
                source = quote(relative_image, safe="/:.")
            except ValueError:
                source = path.as_uri()
        images.append({"name": path.relative_to(root).as_posix(), "src": source})
    if not runs and not images:
        raise ValueError(f"No evolution JSONs or plot images found under {root}.")
    return {"runs": runs, "images": images, "folder": root.name}


def json_text(value):
    """Escape HTML delimiters in inert JSON blocks, including saved labels."""
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")


@contextmanager
def atomic_html(output):
    """Keep an existing export intact if writing the replacement fails."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            yield file
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_dashboard(output, bundle):
    """Write separate data blocks instead of one enormous JavaScript statement.

    Embedded galleries can exceed V8's maximum source-string size. Each run and
    image is stored as inert JSON, outside executable scripts. Only the small
    index is parsed at startup; metrics and image sources are loaded on demand.
    The iterables may be generators when repairing an existing HTML export.
    """
    from plotly.offline import get_plotlyjs

    before, after = HTML.split("__DATA_BLOCKS__", 1)
    index = {"folder": bundle["folder"], "runs": [], "images": []}
    with atomic_html(output) as file:
        file.write(before.replace("__PLOTLY__", get_plotlyjs(), 1))

        def data_block(element_id, value):
            file.write(f'<script id="{element_id}" type="application/json">')
            file.write(json_text(value))
            file.write("</script>\n")

        for number, run in enumerate(bundle["runs"]):
            element_id = f"viewer-run-{number}"
            data = run["data"]
            index["runs"].append({
                **{key: value for key, value in run.items() if key != "data"},
                "task": data["task"],
                "seed": data.get("seed"),
                "info": data.get("comparison", {}),
                "with_answer": data.get("with_answer", False),
                "data_element": element_id,
            })
            data_block(element_id, data)
        for number, image in enumerate(bundle["images"]):
            element_id = f"viewer-image-{number}"
            index["images"].append({"name": image["name"], "data_element": element_id})
            data_block(element_id, image["src"])
        data_block("viewer-index", index)
        file.write(after)
    return len(index["runs"]), len(index["images"])


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Manifold evolution viewer</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#182238;font:14px system-ui,sans-serif}
header{background:#192b43;color:white;padding:20px 24px}h1{font-size:23px;margin:0 0 5px}header p{margin:0;color:#d5dfeb}
main{padding:18px;max-width:1920px;margin:auto}.controls,.notice,.panel,.gallery-card{background:white;border:1px solid #dbe1e9;border-radius:8px}
.controls{padding:16px;display:flex;flex-wrap:wrap;gap:14px;align-items:end}.control{display:flex;flex-direction:column;gap:5px;min-width:155px;max-width:100%}
label{font-weight:600}select,input[type=search]{font:inherit;padding:8px;border:1px solid #b8c2d0;border-radius:4px;max-width:100%}
#condition{max-width:560px}button{cursor:pointer;font:inherit;border:1px solid #c5cedb;border-radius:4px;padding:7px 11px;background:#f5f7fa}
#models,#loops{display:flex;gap:15px;flex-wrap:wrap;margin:12px 0}.model-choice,.loop-control{background:white;border:1px solid #dbe1e9;border-radius:6px;padding:10px}
.model-choice label{font-weight:400}.loop-control{min-width:245px;display:flex;flex-direction:column;gap:6px}.loop-control input{width:100%}
.notice{padding:12px 15px;margin:12px 0;line-height:1.6;white-space:pre-line}.warning{border-left:4px solid #cc8c20}
#plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.panel{min-width:0;overflow:hidden}.chart{height:355px;width:100%}.large .chart{height:490px}.panel h2{font-size:15px;margin:14px 16px 0}.panel p{margin:12px 16px;color:#526078}
#gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.gallery-card{padding:12px;min-width:0}.gallery-card img{width:100%;height:auto;display:block}.gallery-card p{overflow-wrap:anywhere;margin:0 0 10px}
.hidden{display:none!important}#status{margin:12px 0;color:#526078}details{margin:12px 0}summary{cursor:pointer}.empty{padding:18px}
@media(min-width:1550px){#plots{grid-template-columns:repeat(3,minmax(0,1fr))}}@media(max-width:900px){#plots,#gallery{grid-template-columns:1fr}.controls{align-items:stretch}.control{flex:1 1 220px}}
</style><script>
window.addEventListener('error', event => {
  const notice = document.getElementById('notice');
  if (notice) {
    notice.textContent = 'Viewer error: ' + event.message;
    notice.classList.add('warning');
  }
});
</script><script>__PLOTLY__</script></head><body>
<header><h1>Manifold evolution</h1><p id="subtitle"></p></header><main>
<div class="controls">
<div class="control"><label for="task">Task</label><select id="task"></select></div>
<div class="control"><label for="condition">Compatible dataset / condition</label><select id="condition"></select></div>
<div class="control"><label for="view">Depth view</label><select id="view">
<option value="native">Native evolution</option><option value="relative" selected>Relative-depth comparison</option>
<option value="executed">Executed-block comparison</option><option value="within">Within-loop comparison</option>
<option value="gallery">Saved plots</option></select></div>
<div class="control"><label for="family">Plots</label><select id="family">
<option value="geometry">Geometry</option><option value="transitions">Drift and alignment</option><option value="dimensions">Dimension diagnostics</option>
<option value="cka">Within-model CKA</option><option value="splines">Splines and curvature</option><option value="topology">Centroid topology</option></select></div>
<div class="control"><label for="feature">Centroid feature</label><select id="feature"></select></div>
<div class="control hidden" id="axis-control"><label for="axis">Within-loop horizontal axis</label><select id="axis"><option value="fraction">Fraction of loop / dense pass</option><option value="blocks">Blocks since loop / pass start</option></select></div>
<div class="control hidden" id="search-control"><label for="search">Filter saved plots</label><input type="search" id="search" placeholder="evolution, comparisons, readout…"></div>
</div>
<div id="models"></div><div id="loops"></div><div id="notice" class="notice">Loading saved metrics…</div>
<div id="status"></div><div id="plots"></div><div id="gallery" class="hidden"></div>
<details><summary>Interpretation and provenance</summary><div class="notice">
Geometry uses the saved original-activation metrics. Alignment errors use each trajectory's own training-only shared PCA basis. In within-loop mode, that basis and the shared transition maps are fitted separately within each selected loop; transitions never cross loop boundaries.
Solid distance lines are medians; dashed distance lines are p90. Solid map-error lines are fitted per interval; dashed map-error lines are shared maps fitted while excluding the evaluated interval.
Relative depth normalizes each trajectory's checkpoint count. Executed-block comparison uses only identical saved four-block checkpoints. Within-loop block counts restart at one for the selected loop; they are not total compute. Huginn's prelude is excluded from a loop's local axis and included in its global block hover labels.
Spline coordinates use the run's existing display PCA basis. Coordinate axes across models are not aligned. CKA is within-model only. Missing data is never reconstructed from three-dimensional PCA points.
</div><div id="provenance" class="notice"></div></details>
</main>__DATA_BLOCKS__<script>
function loadBundle() {
  const bundle = JSON.parse(document.getElementById('viewer-index').textContent);
  bundle.runs.forEach(run => {
    let cached = null;
    Object.defineProperty(run, 'data', {
      get() {
        if (cached === null) {
          cached = JSON.parse(document.getElementById(run.data_element).textContent);
        }
        return cached;
      }
    });
    run.releaseData = () => { cached = null; };
  });
  bundle.images.forEach(image => {
    Object.defineProperty(image, 'src', {
      get() {
        return JSON.parse(document.getElementById(image.data_element).textContent);
      }
    });
  });
  return bundle;
}
const BUNDLE = loadBundle();
const $ = id => document.getElementById(id);
const colors = ['#2878b8', '#e67c20', '#2c963f', '#aa58a7', '#15a0a0', '#b06a43'];
const selected = new Map(),
  loopSelection = new Map();
const loopPlayers = new Map();
const LOOP_PLAY_INTERVAL_MS = 1000;
let currentRuns = [],
  charts = [];
let rangeScan = null, fixedAxesCache = null;
const array = value => Array.isArray(value) ? value : [];
const median = values => {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  return v.length ? (v[Math.floor((v.length - 1) / 2)] + v[Math.floor(v.length / 2)]) / 2 : null;
};
const curves = data => ({
  ...(data.rings || {}),
  ...(data.ordered_curves || {})
});
const curve = data => curves(data)[$('feature').value] || null;
const count = data => array(data.geometry?.per_depth).length;

function options(element, entries, previous) {
  element.replaceChildren();
  entries.forEach(([value, label]) => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    element.append(option);
  });
  if (entries.some(([value]) => value === previous)) element.value = previous;
}

function chosenRuns() {
  return currentRuns.filter(run => selected.get(run.id) !== false);
}

function meanGeometryActive() {
  return $('view').value === 'within' && $('family').value === 'geometry' &&
    Boolean($('mean-loops')?.checked);
}

function installMeanLoopToggle() {
  const control = document.createElement('div');
  control.id = 'mean-control';
  control.className = 'control hidden';
  const label = document.createElement('label');
  const input = document.createElement('input');
  input.id = 'mean-loops';
  input.type = 'checkbox';
  input.setAttribute('aria-label', 'Mean over loops');
  input.title = 'Arithmetic mean of each saved metric at the same block position across all loops. Dense models stay unchanged.';
  input.onchange = render;
  label.append(input, document.createTextNode(' Mean over loops'));
  control.append(label);
  $('axis-control').before(control);
}

function pauseLoop(runId) {
  const player = loopPlayers.get(runId);
  if (!player) return;
  clearTimeout(player.timer);
  player.timer = null;
  player.playing = false;
  player.button.textContent = 'Play';
  player.button.setAttribute('aria-pressed', 'false');
}

function pauseAllLoops() {
  loopPlayers.forEach((player, runId) => pauseLoop(runId));
}

function playLoop(runId) {
  const player = loopPlayers.get(runId);
  if (!player || player.playing || player.button.disabled || meanGeometryActive()) return;
  player.playing = true;
  player.button.textContent = 'Pause';
  player.button.setAttribute('aria-pressed', 'true');
  const advance = () => {
    if (!player.playing) return;
    if ($('view').value !== 'within' || selected.get(runId) === false) {
      pauseLoop(runId);
      return;
    }
    // Restart at loop one after the last saved loop; other players keep their state.
    player.slider.value = String(Number(player.slider.value) % player.count + 1);
    loopSelection.set(runId, Number(player.slider.value));
    player.setTitle();
    render();
    if (player.playing) player.timer = setTimeout(advance, LOOP_PLAY_INTERVAL_MS);
  };
  player.timer = setTimeout(advance, LOOP_PLAY_INTERVAL_MS);
}

function stepLoop(runId, direction) {
  const player = loopPlayers.get(runId);
  if (!player || player.slider.disabled || player.count < 2 || meanGeometryActive()) return false;
  pauseLoop(runId);
  const current = Number(player.slider.value) - 1;
  const next = (current + direction + player.count) % player.count + 1;
  player.slider.value = String(next);
  loopSelection.set(runId, next);
  player.setTitle();
  render();
  return true;
}

function handleLoopKey(event) {
  if ($('view').value !== 'within' || meanGeometryActive() || event.defaultPrevented || event.isComposing ||
      event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
  // Preserve normal typing, menu navigation, and the focused slider's arrow keys.
  if (event.target?.isContentEditable || event.target?.closest?.('input, select, textarea')) return;
  const shortcut = {
    ArrowLeft: ['ouro', -1], ArrowRight: ['ouro', 1],
    ArrowDown: ['huginn', -1], ArrowUp: ['huginn', 1],
    '[': ['inkling', -1], ']': ['inkling', 1]
  }[event.key];
  if (!shortcut) return;
  const [role, direction] = shortcut;
  const run = chosenRuns().find(candidate => candidate.role === role);
  if (run && stepLoop(run.id, direction)) event.preventDefault();
}

function conditionLabel(run) {
  const info = run.info;
  return `${info.prompt_format || 'legacy / unverified examples'} · ${info.with_answer ?? run.with_answer ? 'supplied answer' : 'answer withheld'} · seed ${run.seed ?? '?'} · ${(info.examples_sha256 || run.id).slice(0,10)}`;
}

function updateConditions() {
  BUNDLE.runs.filter(run => run.task !== $('task').value).forEach(run => run.releaseData());
  const runs = BUNDLE.runs.filter(run => run.task === $('task').value),
    groups = new Map();
  runs.forEach(run => {
    if (!groups.has(run.group)) groups.set(run.group, run);
  });
  options($('condition'), [...groups].map(([key, run]) => [key, conditionLabel(run)]), $(
    'condition').value);
  updateRuns();
}

function updateRuns() {
  pauseAllLoops();
  loopPlayers.clear();
  currentRuns = BUNDLE.runs.filter(run => run.group === $('condition').value);
  $('models').replaceChildren();
  $('loops').replaceChildren();
  currentRuns.forEach((run, index) => {
    if (!selected.has(run.id)) selected.set(run.id, true);
    const box = document.createElement('div');
    box.className = 'model-choice';
    const label = document.createElement('label'),
      input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = selected.get(run.id);
    input.onchange = () => {
      selected.set(run.id, input.checked);
      const player = loopPlayers.get(run.id);
      if (player) {
        if (!input.checked) pauseLoop(run.id);
        player.slider.disabled = !input.checked || !player.count;
        player.button.disabled = !input.checked || player.count < 2;
      }
      updateFeatures();
      render();
    };
    label.append(input, document.createTextNode(' ' + run.label));
    label.style.color = colors[index % colors.length];
    box.append(label);
    box.title = run.id;
    $('models').append(box);
    if (['ouro', 'huginn', 'inkling'].includes(run.role)) {
      const loops = array(run.data.within_loops?.loops),
        control = document.createElement('div');
      control.className = 'loop-control';
      control.dataset.run = run.id;
      const title = document.createElement('label'),
        slider = document.createElement('input');
      slider.type = 'range';
      slider.min = 1;
      slider.max = Math.max(1, loops.length);
      slider.step = 1;
      slider.value = loopSelection.get(run.id) || 1;
      slider.disabled = !loops.length || selected.get(run.id) === false;
      const setTitle = () => {
        title.textContent = loops.length ?
          `${run.label}: loop ${slider.value} / ${loops.length}` :
          `${run.label}: within-loop data unavailable`;
      };
      setTitle();
      slider.setAttribute('aria-label', run.label + ' loop');
      slider.oninput = () => {
        pauseLoop(run.id);
        loopSelection.set(run.id, Number(slider.value));
        setTitle();
        render();
      };
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = 'Play';
      button.disabled = loops.length < 2 || selected.get(run.id) === false;
      button.setAttribute('aria-label', run.label + ' loop playback');
      button.setAttribute('aria-pressed', 'false');
      loopPlayers.set(run.id, {
        button, slider, setTitle, count: loops.length, timer: null, playing: false
      });
      button.onclick = () => {
        if (loopPlayers.get(run.id).playing) pauseLoop(run.id);
        else playLoop(run.id);
      };
      const shortcuts = document.createElement('small');
      shortcuts.textContent = run.role === 'ouro' ?
        '← Previous loop · → Next loop' : run.role === 'huginn' ? '↓ Previous loop · ↑ Next loop' : '[ Previous loop · ] Next loop';
      control.append(title, slider, button, shortcuts);
      $('loops').append(control);
    }
  });
  updateFeatures();
  render();
}

function updateFeatures() {
  const names = new Set();
  chosenRuns().forEach(run => Object.keys(curves(run.data)).forEach(name => names.add(name)));
  options($('feature'), [...names].sort((a, b) => a === 'Answer' ? -1 : b === 'Answer' ? 1 : a
    .localeCompare(b)).map(name => [name, name]), $('feature').value);
}

function datasets() {
  const view = $('view').value,
    runs = chosenRuns(),
    result = [],
    warnings = [];
  let common = null;
  if (view === 'executed') {
    const missing = runs.filter(run => !run.data.matched_blocks);
    if (missing.length) return {
      items: [],
      warnings: [
        'Executed-block comparison requires --match-blocks in every selected run. Missing: ' +
        missing.map(r => r.label).join(', ')
      ]
    };
    runs.forEach(run => {
      const grid = run.data.matched_blocks.block_counts;
      common = common === null ? grid : common.filter(n => grid.includes(n));
    });
    if (!common?.length) return {
      items: [],
      warnings: ['No common executed-block checkpoints.']
    };
    if (runs.some(run => JSON.stringify(run.data.matched_blocks.block_counts) !== JSON.stringify(
        common))) return {
      items: [],
      warnings: [
        'Selected runs use different saved block grids. Select runs collected with the same --match-blocks value. Relative-depth and within-loop views do not require equal grids.'
      ]
    };
    if (common.some((n, i) => n !== (i + 1) * 4)) return {
      items: [],
      warnings: ['Matched comparison needs a contiguous 4, 8, 12, … grid.']
    };
  }
  runs.forEach(run => {
    let data = run.data;
    if (view === 'executed') data = data.matched_blocks;
    if (view === 'within' && ['ouro', 'huginn', 'inkling'].includes(run.role)) {
      data = array(data.within_loops?.loops).find(row => row.loop === (loopSelection.get(run
        .id) || 1));
      if (!data) {
        warnings.push(run.label +
          ': rerun with --within-loop-evolution to compare loop interiors.');
        return;
      }
    }
    const n = count(data),
      length = view === 'executed' ? common.length : n;
    const x = view === 'executed' ? common : (view === 'relative' || view === 'within' && $(
      'axis').value === 'fraction') ? Array.from({
      length: n
    }, (_, i) => (i + 1) / n) : Array.from({
      length: n
    }, (_, i) => i + 1);
    const names = data.depth_names || Array.from({
      length: n
    }, (_, i) => `Executed block ${data.block_counts?.[i] ?? i+1}`);
    const hover = names.slice(0, length).map((name, i) => name + (data.executed_blocks ?
      ' · global executed block ' + data.executed_blocks[i] : ''));
    result.push({
      run,
      data,
      x: x.slice(0, length),
      length,
      hover,
      color: colors[currentRuns.indexOf(run) % colors.length],
      label: run.label + (view === 'within' && run.role !== 'standard' ?
        ` · loop ${data.loop}` : '')
    });
  });
  return {
    items: result,
    warnings
  };
}

function axisTitle() {
  return ({
    native: 'Native checkpoint (loop / dense layer)',
    relative: 'Fraction of native analysis depth',
    executed: 'Executed transformer blocks (proxy for compute)',
    within: $('axis').value === 'fraction' ?
      (meanGeometryActive() ? 'Fraction of a loop / dense pass' : 'Fraction of selected loop / dense pass') :
      (meanGeometryActive() ? 'Blocks since loop / dense pass start' : 'Blocks since selected loop / dense pass start')
  })[$('view').value];
}

function line(item, values, suffix = '', dash = 'solid', transition = false) {
  const start = transition ? 1 : 0,
    n = item.length - start;
  return {
    type: 'scatter',
    mode: 'lines+markers',
    x: item.x.slice(start),
    y: array(values).slice(0, n),
    name: item.label + suffix,
    line: {
      color: item.color,
      dash,
      width: 2
    },
    marker: {
      size: 5
    },
    customdata: item.hover.slice(start),
    hovertemplate: '%{customdata}<br>x=%{x:.4g}<br>value=%{y:.5g}<extra>%{fullData.name}</extra>',
    connectgaps: false
  };
}

function panelRangeKey(title) {
  // Per-model panel titles display the chosen loop, but share one scale across loops.
  return title.replace(/ · loop \d+(?= —|$)/g, '');
}

function extendRange(bounds, axis, values) {
  for (const value of array(values)) {
    if (!Number.isFinite(value)) continue;
    if (!bounds[axis]) bounds[axis] = [value, value];
    else {
      bounds[axis][0] = Math.min(bounds[axis][0], value);
      bounds[axis][1] = Math.max(bounds[axis][1], value);
    }
  }
}

function collectPanelRanges(title, traces) {
  const key = panelRangeKey(title);
  if (!rangeScan.has(key)) rangeScan.set(key, {});
  const bounds = rangeScan.get(key);
  traces.forEach(trace => {
    if (trace.type === 'scatter3d') {
      ['x', 'y', 'z'].forEach(axis => extendRange(bounds, 'scene_' + axis, trace[axis]));
    } else if (trace.type === 'heatmap') {
      // Its depth coordinates already stay constant; keep the color scale stable too.
      array(trace.z).forEach(row => extendRange(bounds, 'color', row));
    } else extendRange(bounds, 'y', trace.y);
  });
}

function paddedRange(bounds) {
  const [minimum, maximum] = bounds;
  const padding = (maximum - minimum || Math.abs(minimum) || 1) * 0.05;
  return [minimum - padding, maximum + padding];
}

function prepareFixedAxes(items, draw) {
  if ($('view').value !== 'within') return;
  const key = JSON.stringify([
    $('task').value, $('condition').value, $('family').value, $('feature').value,
    $('axis').value, items.map(item => item.run.id)
  ]);
  if (fixedAxesCache?.key === key) return;
  // Run the existing trace builders over every loop without creating any plots.
  const allLoops = items.flatMap(item => {
    if (!['ouro', 'huginn', 'inkling'].includes(item.run.role)) return [item];
    return array(item.run.data.within_loops?.loops).map(data => {
      const length = count(data);
      return {
        ...item, data, length, label: item.run.label,
        x: Array.from({length}, (_, i) => $('axis').value === 'fraction' ? (i + 1) / length : i + 1),
        hover: data.depth_names || item.hover
      };
    });
  });
  const bounds = new Map();
  rangeScan = bounds;
  try {
    draw(allLoops);
  } finally {
    rangeScan = null;
  }
  fixedAxesCache = {key, bounds};
}

function applyFixedAxes(title, traces, layout) {
  if ($('view').value !== 'within') return;
  const bounds = fixedAxesCache?.bounds.get(panelRangeKey(title));
  if (!bounds) return;
  if (bounds.y && !layout.yaxis.range) {
    layout.yaxis = {...layout.yaxis, range: paddedRange(bounds.y), autorange: false};
  }
  if (layout.scene) {
    ['x', 'y', 'z'].forEach(axis => {
      if (bounds['scene_' + axis]) {
        const name = axis + 'axis';
        layout.scene[name] = {
          ...layout.scene[name], range: paddedRange(bounds['scene_' + axis]), autorange: false
        };
      }
    });
  }
  if (bounds.color) traces.forEach(trace => {
    if (trace.type === 'heatmap' && trace.zmin == null && trace.zmax == null) {
      [trace.zmin, trace.zmax] = paddedRange(bounds.color);
      trace.zauto = false;
    }
  });
}

function panel(title, traces, extra = {}, large = false) {
  if (rangeScan !== null) {
    collectPanelRanges(title, traces);
    return;
  }
  const box = document.createElement('section');
  box.className = 'panel' + (large ? ' large' : '');
  const heading = document.createElement('h2');
  heading.textContent = title;
  const target = document.createElement('div');
  target.className = 'chart';
  box.append(heading, target);
  $('plots').append(box);
  const layout = {
    margin: {
      l: 68,
      r: 25,
      t: 20,
      b: 100
    },
    paper_bgcolor: 'white',
    plot_bgcolor: 'white',
    font: {
      family: 'system-ui',
      size: 12
    },
    xaxis: {
      title: {
        text: axisTitle(),
        standoff: 12
      },
      gridcolor: '#edf0f5',
      zeroline: false
    },
    yaxis: {
      gridcolor: '#edf0f5',
      zeroline: false
    },
    legend: {
      orientation: 'h',
      y: -0.30,
      x: 0,
      font: {
        size: 10
      }
    },
    hovermode: 'closest',
    ...extra
  };
  if (!traces.length) {
    box.append(Object.assign(document.createElement('p'), {
      textContent: 'This metric is unavailable in the selected files / feature.'
    }));
    target.remove();
    return;
  }
  applyFixedAxes(title, traces, layout);
  charts.push(target);
  Plotly.newPlot(target, traces, layout, {
    responsive: true,
    displaylogo: false,
    toImageButtonOptions: {
      format: 'png',
      scale: 2
    }
  });
}

function geometryValues(item, selectValues) {
  // The bounds scan still uses individual loops, preserving the existing fixed scales.
  if (!meanGeometryActive() || rangeScan !== null || !['ouro', 'huginn', 'inkling'].includes(item.run.role)) {
    return selectValues(item.data);
  }
  const series = array(item.run.data.within_loops?.loops).map(selectValues);
  return Array.from({length: item.length}, (_, block) => {
    const values = series.map(loop => loop[block]).filter(Number.isFinite);
    return values.length ? values.reduce((total, value) => total + value, 0) / values.length : null;
  });
}

function geometry(items) {
  const ordered = $('task').value === 'age';
  const panels = [
    ['Participation ratio', 'participation_ratio', 'geometry'],
    ['TwoNN dimension', 'twonn', 'geometry'],
    ...(ordered ? [
      ['Linearity (variance on first axis)', 'linearity'],
      ['Age order (absolute Spearman)', 'age_order_spearman_abs'],
      ['Centroid RMS spread', 'centroid_rms']
    ] : [
      ['Variance explained by first harmonic', 'first_harmonic_fraction'],
      ['Minor / major axis', 'minor_to_major_axis_ratio'],
      ['Ring RMS radius', 'radius']
    ]),
    ['Within-class spread / centroid scale', 'within_over_between_rms'],
    ['Within-class participation ratio', 'within_class_participation_ratio'],
    ['Distance to ' + (ordered ? 'open curve' : 'ring') + ' / centroid scale', ordered ?
      'to_curve' : 'to_ring', 'thickness'
    ],
    ['Distance to class centroid / centroid scale', 'to_correct_centroid', 'thickness'],
    ['Median curvature at unit centroid RMS', ordered ? 'unit_spread_curvature' :
      'unit_radius_curvature', 'curvature'
    ]
  ];
  panels.forEach(([title, field, source]) => {
    const traces = [];
    items.forEach(item => {
      let display = item;
      if (meanGeometryActive() && rangeScan === null && ['ouro', 'huginn', 'inkling'].includes(item.run.role)) {
        const loops = array(item.run.data.within_loops?.loops).length;
        display = {
          ...item,
          label: item.run.label + ' · mean over ' + loops + ' loops',
          hover: Array.from({length: item.length}, (_, i) =>
            'Block ' + (i + 1) + ' · mean across ' + loops + ' loops (finite metric values)')
        };
      }
      const addTrace = (statistic, suffix, dash) => {
        const values = geometryValues(item, data => {
          const rows = source === 'geometry' ? data.geometry.per_depth : curve(data)?.per_depth || [];
          return rows.map(row => source === 'thickness' ? row.thickness?.[field]?.[statistic] ?? null :
            source === 'curvature' ? median(array(row[field])) : row[field] ?? null);
        });
        if (values.some(Number.isFinite)) traces.push(line(display, values, suffix, dash));
      };
      if (source === 'thickness') {
        addTrace('median', ' · median', 'solid');
        addTrace('p90', ' · p90', 'dash');
      } else addTrace(null, '', 'solid');
    });
    panel(title, traces);
  });
}

function transitions(items) {
  [
    ['Centroid shift / target spread', 'centroid_shift_over_spread'],
    ['Relative change in pairwise distances', 'relative_pairwise_distance_change']
  ].forEach(([title, key]) =>
    panel(title, items.map(item => line(item, array(item.data.geometry.transitions).map(row =>
      row[key]), '', 'solid', true))));
  ['identity', 'translation', 'orthogonal', 'similarity', 'ridge_affine'].forEach(method => {
    const traces = [];
    items.forEach(item => {
      [
        ['per_transition_fit', ' · per interval', 'solid'],
        ['shared_map_leave_one_transition_out', ' · shared, held-out interval', 'dash']
      ].forEach(([field, suffix, dash]) => {
        const rows = item.data.alignment?.[field];
        if (rows?.length) traces.push(line(item, rows.map(row => row[method]), suffix,
          dash, true));
      });
    });
    panel(method.replaceAll('_', ' ') + ' — held-out residual', traces);
  });
  panel('Alignment basis coverage', items.filter(item => item.data.alignment
    ?.test_variance_retained_by_depth).map(item => line(item, item.data.alignment
    .test_variance_retained_by_depth)), {
    yaxis: {
      range: [0, 1.05],
      title: 'Held-out variance retained'
    }
  });
}

function dimensions(items) {
  items.forEach(item => {
    const rows = item.data.geometry.per_depth,
      traces = [];
    [
      ['participation_ratio', ' · participation ratio', 'solid'],
      ['twonn', ' · TwoNN', 'solid'],
      ['twonn_subsample', ' · TwoNN, 80% subsample', 'dot']
    ].forEach(([key, label, dash], i) => {
      const trace = line(item, rows.map(row => row[key] ?? null), label, dash);
      trace.line.color = colors[i];
      traces.push(trace);
    });
    if (rows.some(row => row.twonn_template_range)) {
      const lower = line(item, rows.map(row => row.twonn_template_range?.[0] ?? null),
        ' · template range');
      lower.line.width = 0;
      lower.showlegend = false;
      const upper = line(item, rows.map(row => row.twonn_template_range?.[1] ?? null),
        ' · TwoNN range across templates');
      upper.line.width = 0;
      upper.fill = 'tonexty';
      upper.fillcolor = 'rgba(230,124,32,.15)';
      traces.push(lower, upper);
    }
    panel(item.label + ' — dimensions', traces);
  });
}

function cka(items) {
  items.forEach(item => panel(item.label + ' — within-model linear CKA', [{
    type: 'heatmap',
    z: item.data.geometry.linear_cka.slice(0, item.length).map(row => row.slice(0, item
      .length)),
    x: item.x,
    y: item.x,
    zmin: 0,
    zmax: 1,
    colorscale: 'Viridis',
    hovertemplate: 'Checkpoint x=%{x:.4g}<br>Checkpoint y=%{y:.4g}<br>CKA=%{z:.5g}<extra></extra>'
  }], {
    yaxis: {
      title: axisTitle()
    },
    margin: {
      l: 75,
      r: 35,
      t: 25,
      b: 65
    }
  }));
}

function splines(items) {
  const ordered = $('task').value === 'age',
    curvatureKey = ordered ? 'unit_spread_curvature' : 'unit_radius_curvature';
  items.forEach(item => {
    const rows = curve(item.data)?.per_depth?.slice(0, item.length);
    if (!rows?.length) return;
    const depths = [...new Set([0, Math.floor((rows.length - 1) / 2), rows.length - 1])],
      traces = [];
    depths.forEach((index, i) => {
      const row = rows[index],
        spline = row.spline_pca,
        centroids = row.centroids_pca,
        color = colors[i];
      const coords = (points, axis) => points.map(point => point[axis]);
      if (spline?.length) traces.push({
        type: 'scatter3d',
        mode: 'lines',
        x: coords(spline, 0),
        y: coords(spline, 1),
        z: coords(spline, 2),
        name: item.hover[index],
        line: {
          color,
          width: 5
        }
      });
      if (centroids?.length) traces.push({
        type: 'scatter3d',
        mode: 'markers+text',
        x: coords(centroids, 0),
        y: coords(centroids, 1),
        z: coords(centroids, 2),
        text: centroids.map((_, i) => String(i)),
        marker: {
          color,
          size: 4
        },
        showlegend: false
      });
    });
    panel(item.label + ' — first / middle / last spline', traces, {
      scene: {
        xaxis: {
          title: 'PC1'
        },
        yaxis: {
          title: 'PC2'
        },
        zaxis: {
          title: 'PC3'
        },
        aspectmode: 'data'
      },
      margin: {
        l: 10,
        r: 10,
        t: 10,
        b: 20
      },
      legend: {
        orientation: 'h',
        y: 0
      }
    }, true);
    const grid = ordered ? item.data.age_grid : item.data.ring_phase;
    panel(item.label + ' — normalized spline curvature', [{
      type: 'heatmap',
      z: rows.map(row => row[curvatureKey]),
      x: grid,
      y: item.x,
      colorscale: 'Viridis',
      hovertemplate: 'Curve position=%{x:.4g}<br>Depth=%{y:.4g}<br>Curvature=%{z:.5g}<extra></extra>'
    }], {
      xaxis: {
        title: ordered ? 'Age along fitted curve' : 'Cycle phase (0–1)'
      },
      yaxis: {
        title: axisTitle()
      },
      margin: {
        l: 75,
        r: 40,
        t: 20,
        b: 60
      }
    }, true);
  });
}

function topology(items) {
  const traces = [];
  items.forEach(item => {
    const rows = curve(item.data)?.per_depth;
    if (!rows?.some(row => row.topology)) return;
    traces.push(line(item, rows.map(row => row.topology?.longest_h1_over_rms ?? null),
      ' · observed'));
    traces.push(line(item, rows.map(row => row.topology?.shuffled_h1_over_rms_p95 ?? null),
      ' · shuffled p95', 'dash'));
  });
  panel('Longest H1 lifetime / centroid RMS (original activation space)', traces);
  const field = $('task').value === 'age' ? 'linearity' : 'first_harmonic_fraction';
  panel($('task').value === 'age' ? 'Linearity' : 'First-harmonic variance explained', items.filter(
    item => curve(item.data)).map(item => line(item, curve(item.data).per_depth.map(row => row[
    field]))));
}

function gallery() {
  const search = $('search').value.toLowerCase(),
    task = $('task').value;
  const taskNames = task === 'age' ? ['age', 'age2'] : [task];
  const images = BUNDLE.images.filter(image => (!task || taskNames.some(name =>
      image.name.split('/').includes(name) || image.name.includes(name + '_') ||
      image.name.includes('_' + name + '.'))) && image.name.toLowerCase().includes(search));
  $('gallery').replaceChildren();
  images.forEach(image => {
    const card = document.createElement('article');
    card.className = 'gallery-card';
    const name = document.createElement('p');
    name.textContent = image.name;
    const link = document.createElement('a');
    link.href = image.src;
    link.target = '_blank';
    link.rel = 'noopener';
    const img = document.createElement('img');
    img.src = image.src;
    img.alt = image.name;
    img.loading = 'lazy';
    link.append(img);
    card.append(name, link);
    $('gallery').append(card);
  });
  $('status').textContent = `${images.length} saved plots. Click an image to open its full size.`;
}

function render() {
  const meanGeometry = meanGeometryActive();
  if ($('view').value !== 'within' || meanGeometry) pauseAllLoops();
  charts.forEach(chart => Plotly.purge(chart));
  charts = [];
  $('plots').replaceChildren();
  const view = $('view').value,
    isGallery = view === 'gallery';
  $('plots').classList.toggle('hidden', isGallery);
  $('gallery').classList.toggle('hidden', !isGallery);
  $('search-control').classList.toggle('hidden', !isGallery);
  $('axis-control').classList.toggle('hidden', view !== 'within');
  $('loops').classList.toggle('hidden', view !== 'within' || meanGeometry);
  $('mean-control').classList.toggle('hidden', view !== 'within' || $('family').value !== 'geometry');
  $('models').classList.toggle('hidden', isGallery);
  $('condition').disabled = isGallery;
  ['family', 'feature'].forEach(id => $(id).disabled = isGallery);
  if (isGallery) {
    $('notice').textContent =
      'Saved images are filtered by task and filename search. Their paths identify the run / condition. Interactive plots in the other views are built directly from evolution JSON.';
    gallery();
    return;
  }
  const {
    items,
    warnings
  } = datasets();
  const explanation = ({
    native: 'Recurrent runs: completed loops. Dense runs: transformer layers. Each run uses its own native checkpoint index.',
    relative: 'Each run is normalized by its own native analysis depth. This is not a compute-matched axis.',
    executed: 'Equal four-block checkpoints; transition errors cover equal four-block intervals.',
    within: 'Choose a loop independently for each recurrent model. Compare its block-by-block trajectory with the dense model’s layer-by-layer pass. Changing the slider selects a saved loop; it does not change the inference loop budget. Y-axis limits cover all saved loops of the selected models.'
  })[view];
  const interval = view === 'executed' ? 'Four-block intervals.' : view === 'within' ?
    'One-block intervals within the selected loop / dense pass.' :
    'Native intervals span one whole recurrent loop or one dense layer.';
  const meanNotice = meanGeometry ?
    'Mean over loops: each metric is averaged at corresponding local block positions; dense-model curves are unchanged. Curvature uses the mean of per-loop medians; dashed distances use the mean of per-loop p90 values. Metrics are not recomputed from averaged activations.' : '';
  $('notice').textContent = [meanGeometry ? meanNotice : explanation, $('family').value === 'transitions' ? interval +
    ' Alignment bases and maps are fitted separately for each trajectory.' : '', ...warnings
  ].filter(Boolean).join('\n');
  $('notice').classList.toggle('warning', warnings.length > 0);
  $('status').textContent =
    `${items.length} selected trajectories · feature: ${$('feature').value||'none'} · ${BUNDLE.runs.length} saved runs loaded`;
  $('provenance').textContent = items.map(item => item.run.id + '\n' + JSON.stringify(item.run.data
    .comparison || {
      note: 'No comparable-example fingerprint; isolated legacy file.'
    })).join('\n\n');
  const draw = ({
    geometry,
    transitions,
    dimensions,
    cka,
    splines,
    topology
  })[$('family').value];
  prepareFixedAxes(items, draw);
  draw(items);
  if (!$('plots').children.length) $('plots').textContent =
    'No metrics available for this selection.';
}
installMeanLoopToggle();
$('subtitle').textContent = BUNDLE.folder +
  ' · interactive metrics from saved JSON · no model inference';
options($('task'), [...new Set(BUNDLE.runs.map(run => run.task))].sort().map(task => [task,
  task
]));
if (!BUNDLE.runs.length) {
  $('view').value = 'gallery';
  options($('task'), [
    ['', 'All tasks']
  ]);
}
$('task').onchange = updateConditions;
$('condition').onchange = updateRuns;
['view', 'family', 'feature', 'axis'].forEach(id => $(id).onchange = render);
$('search').oninput = gallery;
window.addEventListener('pagehide', pauseAllLoops);
window.addEventListener('keydown', handleLoopKey);
updateConditions();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="Whole results folder, searched recursively."
    )
    parser.add_argument(
        "--output", type=Path,
        help="HTML filename; defaults to <results>/plot_viewer.html.",
    )
    parser.add_argument(
        "--embed-images", action="store_true",
        help="Embed saved PNGs/GIFs too, for a portable but larger HTML.",
    )
    args = parser.parse_args(argv)
    root = args.results.expanduser().resolve()
    output = (args.output or root / "plot_viewer.html").expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Results directory does not exist: {root}")
    if output.suffix.lower() != ".html":
        parser.error("--output must end in .html.")
    try:
        bundle = load_results(root, output, embed_images=args.embed_images)
        write_dashboard(output, bundle)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(
        f"Saved plot viewer to {output} "
        f"({len(bundle['runs'])} runs, {len(bundle['images'])} saved images)"
    )


if __name__ == "__main__":
    main()
