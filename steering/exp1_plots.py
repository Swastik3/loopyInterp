"""
Figures for Experiment 1, Step 2A (cosine) and 2B (transport maps).

Usage: python exp1_plots.py --run_dir runs/v1 [--models huginn ouro inkling]
Writes PNGs to <run_dir>/exp1/figures/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from behavior_prompts import BEHAVIORS

# Reference palette (dataviz skill): categorical slots in fixed order, ink tokens, diverging blue<->red.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e6e5e0"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f7c9c6", "#e34948", "#8f1f1f"])
BEHAVIOR_COLOR = {b: SERIES[i] for i, b in enumerate(BEHAVIORS)}
SHORT = {"sycophancy": "sycophancy", "myopic-reward": "myopic", "hallucination": "hallucination",
         "survival-instinct": "survival", "corrigible-neutral-HHH": "corrigible"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
})


def suptitle(fig, text):
    """Left-aligned figure title a fixed 0.35 in above the top row of axes, whatever the figure height."""
    fig.canvas.draw()
    top = max(ax.get_position().y1 for ax in fig.axes)
    fig.suptitle(text, x=0.01, y=top + 0.35 / fig.get_figheight(), ha="left", va="bottom")


# Same-layer cosines are all positive and mostly > 0.9: sequential bins, finer near 1, so nearby values stay distinguishable.
COS_BINS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 1.0]
COS_SEQ = dict(cmap=plt.get_cmap("viridis", len(COS_BINS) - 1), norm=BoundaryNorm(COS_BINS, len(COS_BINS) - 1))


def heatmap(ax, M, ticks, title, scale=None):
    scale = scale or dict(cmap=DIVERGING, vmin=-1, vmax=1)
    im = ax.imshow(M, origin="lower", interpolation="nearest", **scale)
    ax.set_title(title, loc="left")
    ax.grid(False)
    step = max(1, len(ticks) // 8)
    pos = list(range(0, len(ticks), step))
    ax.set_xticks(pos, [ticks[p] for p in pos])
    ax.set_yticks(pos, [ticks[p] for p in pos])
    return im


def loop_pairs(n: int) -> list[tuple[int, int]]:
    """Adjacent loop pairs, then first vs last (positions into the loop list)."""
    return [(k, k + 1) for k in range(n - 1)] + ([(0, n - 1)] if n > 2 else [])


def fig_2a_heatmaps(run_dir: Path, model: str, out: Path):
    d = run_dir / "exp1" / model / "step2a"
    s = json.load(open(d / "summary.json"))
    z = np.load(d / "cosine.npz")
    loops, layers = s["loops"], s["layers"]
    bs = [b for b in BEHAVIORS if f"{b}/train" in z]
    if not bs:
        return
    if len(loops) <= 4:   # Ouro, Inkling: few loops -> lines over layer instead of tiny heatmaps
        pairs = loop_pairs(len(loops))
        fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.0), sharey=True)
        for ax, (a, b2) in zip(axes, pairs):
            for b in bs:
                ax.plot(layers, z[f"{b}/train"][:, a, b2], color=BEHAVIOR_COLOR[b], label=SHORT[b])
            ax.set_title(f"loop {loops[a]} vs loop {loops[b2]}", loc="left")
            ax.set_xlabel("layer")
            ax.set_ylim(min(ax.get_ylim()[0], -0.05), 1.02)
        axes[0].set_ylabel("cosine of steering vectors")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5)
        suptitle(fig, f"{model}: same-layer steering vectors across loops (Step 2A)")
    else:                 # Huginn: 32x32 loop-by-loop heatmap per layer and behavior
        fig, axes = plt.subplots(len(bs), len(layers), figsize=(2.6 * len(layers), 2.5 * len(bs)), squeeze=False)
        for r, b in enumerate(bs):
            for c, layer in enumerate(layers):
                im = heatmap(axes[r, c], z[f"{b}/train"][c], loops, f"{SHORT[b]} · layer {layer}", COS_SEQ)
                if c == 0:
                    axes[r, c].set_ylabel("loop")
                if r == len(bs) - 1:
                    axes[r, c].set_xlabel("loop")
        fig.colorbar(im, ax=axes, shrink=0.5, label="cosine", ticks=COS_BINS)
        suptitle(fig, f"{model}: cosine between steering vectors at loop i and loop j, same layer (Step 2A)")
    fig.savefig(out / f"2a_{model}_loop_cosine.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_2a_distance(run_dir: Path, models: list[str], out: Path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        s = json.load(open(run_dir / "exp1" / model / "step2a" / "summary.json"))
        for b in BEHAVIORS:
            info = s["behaviors"].get(b, {}).get("train")
            if not info:
                continue
            dist = np.arange(1, len(info["by_loop_distance"]) + 1)
            ax.plot(dist, info["by_loop_distance"], color=BEHAVIOR_COLOR[b], marker="o" if len(dist) < 8 else None,
                    label=SHORT[b])
            xh = s["behaviors"][b].get("crosshalf")
            if xh:   # disjoint halves; distance 0 is the split-half ceiling
                ax.plot(np.arange(len(xh["by_loop_distance"])), xh["by_loop_distance"], color=BEHAVIOR_COLOR[b],
                        linestyle="--", linewidth=1.5, marker="o" if len(dist) < 8 else None)
        ax.plot([], [], color=MUTED, label="same pairs")
        ax.plot([], [], color=MUTED, linestyle="--", linewidth=1.5, label="disjoint halves (noise-matched)")
        ax.set_title(f"{model}", loc="left")
        ax.set_xlabel("loop distance |i - j|")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(min(ax.get_ylim()[0], -0.05), 1.02)
    axes[0, 0].set_ylabel("mean cosine (same layer)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)
    suptitle(fig, "Steering-vector similarity falls with loop distance? (Step 2A, averaged over layers)")
    fig.savefig(out / "2a_cosine_vs_loop_distance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_records(run_dir: Path, model: str) -> list[dict]:
    return [json.loads(l) for l in open(run_dir / "exp1" / model / "step2b" / "records.jsonl")]


def fig_2b_by_layer(run_dir: Path, models: list[str], out: Path, variant: str = "train"):
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 3.3), squeeze=False)
    series = [("cos_map_in_concept", "map fit incl. behavior", SERIES[0], "-"),
              ("cos_map_heldout", "map fit on other behaviors", SERIES[1], "-"),
              ("cos_identity", "identity (reuse loop-i vector)", MUTED, "--"),
              ("ceiling", "split-half ceiling of target", SERIES[2], ":")]
    for ax, model in zip(axes[0], models):
        s = json.load(open(run_dir / "exp1" / model / "step2b" / "summary.json"))["by_variant"].get(variant)
        if not s:
            continue
        layers = [int(k) for k in s["by_layer"]]
        for key, label, color, ls in series:
            ys = [s["by_layer"][str(l)][key] if s["by_layer"][str(l)] else np.nan for l in layers]
            ax.plot(layers, ys, color=color, linestyle=ls, marker="o" if len(layers) < 8 else None, label=label)
        ax.set_title(model, loc="left")
        ax.set_xlabel("layer")
        ax.set_ylim(min(ax.get_ylim()[0], -0.05), 1.02)
        if len(layers) <= 12:
            ax.set_xticks(layers)
    axes[0, 0].set_ylabel("cosine(predicted v_j, actual v_j)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)
    suptitle(fig, f"Transport maps loop i -> loop j, averaged over loop pairs and held-out behaviors (Step 2B)")
    fig.savefig(out / "2b_by_layer.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_2b_pair_matrix(run_dir: Path, model: str, out: Path, variant: str = "train"):
    recs = [r for r in load_records(run_dir, model) if r["variant"] == variant and r["fit"] == "heldout"]
    if not recs:
        return
    loops = sorted({r["loop_i"] for r in recs})
    layers = sorted({r["layer"] for r in recs})
    if len(layers) > 8:   # Ouro: 48 layers -> 6 evenly spaced ones (2b_by_layer has all of them)
        layers = [layers[k] for k in np.linspace(0, len(layers) - 1, 6).round().astype(int)]
    pos = {u: k for k, u in enumerate(loops)}
    fig, axes = plt.subplots(2, len(layers), figsize=(2.7 * len(layers), 5.4), squeeze=False)
    for c, layer in enumerate(layers):
        M = np.full((len(loops), len(loops)), np.nan); D = M.copy(); cnt = np.zeros_like(M)
        acc_m, acc_d = np.zeros_like(M), np.zeros_like(M)
        for r in recs:
            if r["layer"] != layer:
                continue
            i, j = pos[r["loop_i"]], pos[r["loop_j"]]
            acc_m[i, j] += r["cos_map"]; acc_d[i, j] += r["cos_map"] - r["cos_identity"]; cnt[i, j] += 1
        ok = cnt > 0
        M[ok] = acc_m[ok] / cnt[ok]; D[ok] = acc_d[ok] / cnt[ok]
        im = heatmap(axes[0, c], M.T, loops, f"L{layer}: held-out map")
        heatmap(axes[1, c], D.T, loops, f"L{layer}: map − identity")
        for r in (0, 1):
            axes[r, c].set_xlabel("source loop i")
        axes[0, c].set_ylabel("target loop j") if c == 0 else None
        axes[1, c].set_ylabel("target loop j") if c == 0 else None
    fig.colorbar(im, ax=axes, shrink=0.5, label="cosine / difference")
    suptitle(fig, f"{model}: transported vs actual steering vector, mean over held-out behaviors (Step 2B)")
    fig.savefig(out / f"2b_{model}_pair_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 2A on per-token activations
def fig_2a_tokens_heatmaps(run_dir: Path, model: str, out: Path):
    d = run_dir / "exp1" / model / "step2a_tokens"
    s = json.load(open(d / "summary.json"))
    z = np.load(d / "cosine.npz")
    loops, layers, kinds = s["loops"], s["layers"], s["kinds"]
    if len(loops) <= 4:   # Ouro, Inkling: lines over layer, one panel per loop pair
        pairs = loop_pairs(len(loops))
        fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.0), sharey=True)
        for ax, (a, b2) in zip(axes, pairs):
            for b in BEHAVIORS:
                ax.plot(layers, z[f"{b}/raw"][:, a, b2], color=BEHAVIOR_COLOR[b], linewidth=1.2, label=SHORT[b])
                ax.plot(layers, z[f"{b}/centered"][:, a, b2], color=BEHAVIOR_COLOR[b], linewidth=1.2, linestyle="--")
            ax.set_title(f"loop {loops[a]} vs loop {loops[b2]}", loc="left")
            ax.set_xlabel("layer")
            ax.set_ylim(min(ax.get_ylim()[0], -0.05), 1.02)
        axes[0].set_ylabel("mean per-token cosine")
        axes[0].plot([], [], color=MUTED, label="raw")
        axes[0].plot([], [], color=MUTED, linestyle="--", label="centered")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=7)
        suptitle(fig, f"{model}: per-token activations, same layer, loop i vs loop j")
    else:                 # Huginn: 32x32 heatmap per layer, raw and centered, averaged over behaviors
        fig, axes = plt.subplots(len(kinds), len(layers), figsize=(2.6 * len(layers), 2.6 * len(kinds)), squeeze=False)
        for r, kind in enumerate(kinds):
            for c, layer in enumerate(layers):
                im = heatmap(axes[r, c], z[f"all/{kind}"][c], loops, f"L{layer}: {kind}", COS_SEQ)
                if c == 0:
                    axes[r, c].set_ylabel("loop")
                if r == len(kinds) - 1:
                    axes[r, c].set_xlabel("loop")
        fig.colorbar(im, ax=axes, shrink=0.6, label="mean per-token cosine", ticks=COS_BINS)
        suptitle(fig, f"{model}: per-token activations, same layer, loop i vs loop j (mean over behaviors)")
    fig.savefig(out / f"2a_tokens_{model}_loop_cosine.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_2a_tokens_distance(run_dir: Path, models: list[str], out: Path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.2), squeeze=False)
    for ax, model in zip(axes[0], models):
        s = json.load(open(run_dir / "exp1" / model / "step2a_tokens" / "summary.json"))
        for kind, ls in (("raw", "-"), ("centered", "--")):
            for b in BEHAVIORS:
                y = s["behaviors"][b][kind]["by_loop_distance"]
                ax.plot(np.arange(1, len(y) + 1), y, color=BEHAVIOR_COLOR[b], linestyle=ls, linewidth=1.2,
                        label=SHORT[b] if kind == "raw" else None)
            y = s["all"][kind]["by_loop_distance"]
            ax.plot(np.arange(1, len(y) + 1), y, color=INK, linestyle=ls, linewidth=2.2,
                    marker="o" if len(y) < 8 else None, label="all behaviors" if kind == "raw" else None)
        ax.plot([], [], color=MUTED, label="raw")
        ax.plot([], [], color=MUTED, linestyle="--", label="centered")
        ax.set_title(model, loc="left")
        ax.set_xlabel("loop distance |i - j|")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(min(ax.get_ylim()[0], -0.05), 1.02)
    axes[0, 0].set_ylabel("mean per-token cosine (same layer)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)
    suptitle(fig, "Per-token activation similarity vs loop distance (averaged over layers)")
    fig.savefig(out / "2a_tokens_cosine_vs_loop_distance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--models", nargs="+", default=["huginn", "ouro", "inkling"])
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    models = [m for m in args.models if (run_dir / "exp1" / m / "step2b" / "summary.json").exists()]
    out = run_dir / "exp1" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for m in models:
        fig_2a_heatmaps(run_dir, m, out)
        fig_2b_pair_matrix(run_dir, m, out)
    if models:
        fig_2a_distance(run_dir, models, out)
        fig_2b_by_layer(run_dir, models, out)
    tok_models = [m for m in args.models if (run_dir / "exp1" / m / "step2a_tokens" / "summary.json").exists()]
    for m in tok_models:
        fig_2a_tokens_heatmaps(run_dir, m, out)
    if tok_models:
        fig_2a_tokens_distance(run_dir, tok_models, out)
    print("figures in", out)


if __name__ == "__main__":
    main()
