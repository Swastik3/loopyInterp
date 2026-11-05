"""Offline interactive views of saved manifold PCA points; no model required."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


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
            tickvals=ticks,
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
    color_buttons = []
    for feature in features:
        feature_colors, settings = color_settings(labels, feature)
        color_buttons.append(
            {
                "label": feature,
                "method": "update",
                "args": [
                    {"marker.color": [feature_colors] * len(depths)},
                    {"coloraxis": settings},
                ],
            }
        )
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
                x=points[index, :, 0],
                y=points[index, :, 1],
                z=points[index, :, 2],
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
        height=800,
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
                "type": "dropdown",
                "x": 0.4,
                "y": -0.18,
                "active": features.index(label),
                "buttons": color_buttons,
            },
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
    figure.write_html(
        path,
        include_plotlyjs=True,
        full_html=True,
        auto_play=False,
        config={"scrollZoom": True, "displaylogo": False, "responsive": True},
    )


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
        if destination.exists():
            parser.error(
                f"Viewer already exists: {destination}; choose another --output."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_interactive(payload, destination)
        print(f"Saved interactive viewer to {destination}")


if __name__ == "__main__":
    main()
