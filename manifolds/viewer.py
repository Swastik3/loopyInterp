"""Offline interactive views of saved manifold PCA points; no model required."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


VIEWER_SCRIPT = r"""
const graph = document.getElementById('manifold-plot');
const featureData = __FEATURE_DATA__;
const featurePicker = document.getElementById('feature-picker');
const centroidToggle = document.getElementById('centroid-toggle');
const status = document.getElementById('view-status');
const original = graph.data.map(trace => ({
    x: Array.from(trace.x), y: Array.from(trace.y), z: Array.from(trace.z),
    text: Array.from(trace.text)
}));
const centroidCache = new Map();

function centroidPoints(feature) {
    if (!centroidCache.has(feature)) {
        const groups = featureData[feature].groups;
        const points = original.map(trace => {
            const coordinates = groups.map(group => {
                const sum = [0, 0, 0];
                for (const index of group.indices) {
                    sum[0] += trace.x[index];
                    sum[1] += trace.y[index];
                    sum[2] += trace.z[index];
                }
                return sum.map(value => value / group.indices.length);
            });
            return {
                x: coordinates.map(point => point[0]),
                y: coordinates.map(point => point[1]),
                z: coordinates.map(point => point[2]),
                text: groups.map(group => group.hover)
            };
        });
        centroidCache.set(feature, points);
    }
    return centroidCache.get(feature);
}

// Serialize updates so quick changes cannot leave colors and grouping out of sync.
let updates = Promise.resolve();
function updateView() {
    const feature = featurePicker.value;
    const centroids = centroidToggle.checked;
    updates = updates.then(async () => {
        const settings = featureData[feature];
        const points = centroids ? centroidPoints(feature) : original;
        const colors = centroids
            ? settings.groups.map(group => group.color) : settings.colors;
        await Plotly.restyle(graph, {
            x: points.map(trace => trace.x),
            y: points.map(trace => trace.y),
            z: points.map(trace => trace.z),
            text: points.map(trace => trace.text),
            'marker.color': points.map(() => colors),
            'marker.size': centroids ? 7 : 3,
            'marker.opacity': centroids ? 0.95 : 0.65
        });
        await Plotly.relayout(graph, {coloraxis: settings.coloraxis});
        status.textContent = centroids
            ? `Centroids by ${feature}: ${settings.groups.length} groups per depth`
            : `Individual points colored by ${feature}`;
    }).catch(error => {
        status.textContent = `Could not update view: ${error.message}`;
        console.error(error);
    });
}
featurePicker.addEventListener('change', updateView);
centroidToggle.addEventListener('change', updateView);

function resizePlot() {
    const toolbar = document.getElementById('viewer-toolbar');
    graph.style.height = `${Math.max(520, window.innerHeight - toolbar.offsetHeight)}px`;
    Plotly.Plots.resize(graph);
}
new ResizeObserver(resizePlot).observe(document.getElementById('viewer-toolbar'));
window.addEventListener('resize', resizePlot);
resizePlot();
"""


def color_settings(labels, label):
    """Return marker values and a shared color scale for one scalar feature."""
    values = np.asarray([row[label] for row in labels])
    categorical = values.dtype.kind not in "iuf" or label == "day_idx"
    categories, indices = np.unique(values, return_inverse=True)
    color = indices if categorical else values
    colorbar = {"title": {"text": escape(label)}, "x": -0.13}
    if categorical:
        ticks = np.unique(
            np.linspace(0, len(categories) - 1, min(12, len(categories))).astype(int)
        )
        colorbar.update(
            tickvals=ticks.tolist(),
            ticktext=[
                DAYS[int(categories[index])]
                if label == "day_idx"
                else escape(str(categories[index]))
                for index in ticks
            ],
        )
    return color.tolist(), {
        "colorscale": "Turbo",
        "cmin": float(np.min(color)),
        "cmax": float(np.max(color)) + (1 if np.ptp(color) == 0 else 0),
        "colorbar": colorbar,
    }


def write_interactive(payload, path):
    """Export saved PCA points as a standalone, offline Plotly viewer."""
    import plotly.graph_objects as go

    points = np.asarray(payload["points"], dtype=float)
    depths = payload["depth_names"]
    prompts, labels = payload["prompts"], payload["labels"]
    if points.shape != (len(depths), len(prompts), 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite PCA points shaped [depth, prompt, 3].")
    label = payload["color_label"]
    if not depths or not prompts or len(labels) != len(prompts):
        raise ValueError("PCA points, prompts, labels, and depths must align.")
    features = [
        key
        for key in labels[0]
        if all(
            key in row and isinstance(row[key], (str, int, float, bool))
            for row in labels
        )
    ]
    if label not in features:
        raise ValueError(f"Color feature {label!r} must be a saved scalar label.")
    color, coloraxis = color_settings(labels, label)
    feature_data = {}
    for feature in features:
        feature_colors, settings = color_settings(labels, feature)
        values, indices = np.unique(
            [row[feature] for row in labels], return_inverse=True
        )
        groups = []
        for index, value in enumerate(values):
            members = np.flatnonzero(indices == index).tolist()
            value_text = DAYS[int(value)] if feature == "day_idx" else str(value)
            groups.append(
                {
                    "indices": members,
                    "color": feature_colors[members[0]],
                    "hover": f"{escape(feature)}: {escape(value_text)}<br>Prompts: {len(members)}",
                }
            )
        feature_data[feature] = {
            "colors": feature_colors,
            "coloraxis": settings,
            "groups": groups,
        }
    hover = [
        escape(prompt).replace("\n", "<br>")
        + "<br>"
        + "<br>".join(
            f"{escape(str(key))}: {escape(str(value))}" for key, value in row.items()
        )
        for prompt, row in zip(prompts, labels)
    ]
    figure = go.Figure()
    for index, depth in enumerate(depths):
        figure.add_trace(
            go.Scatter3d(
                x=points[index, :, 0].tolist(),
                y=points[index, :, 1].tolist(),
                z=points[index, :, 2].tolist(),
                mode="markers",
                name=escape(depth),
                text=hover,
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                marker={
                    "size": 3,
                    "opacity": 0.65,
                    "color": color,
                    "coloraxis": "coloraxis",
                },
            )
        )

    # Frames only change visibility; coordinates and hover text are stored once.
    frame_names = ["all", *[str(index) for index in range(len(depths))]]
    figure.frames = [
        go.Frame(
            name=name,
            traces=list(range(len(depths))),
            data=[
                go.Scatter3d(visible=name == "all" or name == str(index))
                for index in range(len(depths))
            ],
        )
        for name in frame_names
    ]
    immediate = {
        "mode": "immediate",
        "frame": {"duration": 0, "redraw": True},
        "transition": {"duration": 0},
    }
    steps = [
        {"label": depth, "method": "animate", "args": [[name], immediate]}
        for name, depth in zip(frame_names, ["All depths", *depths])
    ]
    axes = {}
    for index, axis in enumerate(("xaxis", "yaxis", "zaxis")):
        low, high = points[:, :, index].min(), points[:, :, index].max()
        padding = max((high - low) * 0.08, 1e-5)
        axes[axis] = {
            "title": f"Shared PC {index + 1}",
            "range": [low - padding, high + padding],
            "autorange": False,
        }
    variance = payload["pca"]["explained_variance_ratio"]
    variance_text = " | ".join(
        f"PC {index + 1}: {value:.1%}" for index, value in enumerate(variance)
    )
    fit_mode = escape(payload["pca"].get("fit_mode", "pooled"))
    run = payload["run"]
    figure.update_layout(
        title={
            "text": f"{escape(payload['manifold'])} | {escape(run['model'])}<br><sup>PCA fit: {fit_mode} | {variance_text}</sup>",
            "x": 0.5,
        },
        scene={
            **axes,
            "aspectmode": "cube",
            "dragmode": "orbit",
            "uirevision": "shared-pca",
        },
        uirevision="shared-pca",
        coloraxis=coloraxis,
        legend={"title": {"text": "Captured depth"}, "x": 1.02},
        margin={"l": 140, "r": 160, "t": 100, "b": 150},
        autosize=True,
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "View: "},
                "steps": steps,
                "y": -0.03,
            }
        ],
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0,
                "y": -0.18,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            frame_names[1:],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 500, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                            },
                        ],
                    },
                ],
            },
        ],
    )
    # Native HTML controls live outside Plotly's SVG and cannot be clipped by it.
    options = "".join(
        f'<option value="{escape(feature, quote=True)}"'
        + (" selected" if feature == label else "")
        + f">{escape(feature)}</option>"
        for feature in features
    )
    feature_json = json.dumps(feature_data, ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    script = VIEWER_SCRIPT.replace("__FEATURE_DATA__", feature_json)
    chart = figure.to_html(
        include_plotlyjs=True,
        full_html=False,
        auto_play=False,
        div_id="manifold-plot",
        default_width="100%",
        default_height="700px",
        post_script=script,
        config={"scrollZoom": True, "displaylogo": False, "responsive": True},
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(payload["manifold"])} manifold viewer</title>
<style>
body {{ margin: 0; font: 14px system-ui, sans-serif; background: white; }}
#viewer-toolbar {{ position: sticky; top: 0; z-index: 10000; display: flex;
    align-items: center; flex-wrap: wrap; gap: 12px 20px; padding: 12px 16px;
    background: white; border-bottom: 1px solid #ddd; }}
#viewer-toolbar label {{ display: flex; align-items: center; gap: 8px; }}
#feature-picker {{ font: inherit; padding: 6px; min-width: 160px;
    max-width: min(360px, 65vw); }}
#centroid-toggle {{ width: 18px; height: 18px; }}
#view-status {{ color: #555; }}
</style>
</head>
<body>
<div id="viewer-toolbar" role="group" aria-label="Manifold display options">
<label for="feature-picker">Feature <select id="feature-picker">{options}</select></label>
<label for="centroid-toggle"><input id="centroid-toggle" type="checkbox">Centroids by feature</label>
<span id="view-status" role="status">Individual points colored by {escape(label)}</span>
</div>
{chart}
</body>
</html>
"""
    Path(path).write_text(document, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "json_files", nargs="+", type=Path, help="Saved pca_<experiment>.json files."
    )
    parser.add_argument(
        "--label", help="Color by another label already saved in the JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output parent within manifolds/; model/task subfolders added. Default: beside each JSON.",
    )
    args = parser.parse_args(argv)
    for source in args.json_files:
        with source.open(encoding="utf-8") as file:
            payload = json.load(file)
        if args.label:
            payload["color_label"] = args.label
        parent = (
            args.output / payload["run"]["model"] / payload["manifold"]
            if args.output
            else source.parent
        )
        destination = (
            parent / f"view_{source.stem.removeprefix('pca_')}.html"
        ).resolve()
        if not destination.is_relative_to(HERE):
            parser.error("All outputs must stay within the manifolds directory.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_interactive(payload, destination)
        print(f"Saved interactive viewer to {destination}")


if __name__ == "__main__":
    main()
