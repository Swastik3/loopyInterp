"""Paper Figure 2: cross-loop steering heatmaps (Ouro-2.6B, Inkling 2 Mini). Usage: python cross_loop_heatmap.py [out.png]"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
R = Path(__file__).resolve().parents[1] / "runs" / "v1" / "exp2"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R.parent / "figures" / "cross_loop_steering_heatmap_inkling.png"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 14})
BEH = [("myopic-reward", "scale \u22125 to 5"), ("corrigible-neutral-HHH", "scale \u22125 to 5")]
MODELS = [("ouro", "Ouro-2.6B"), ("inkling", "Inkling 2 Mini")]

def grid(model, b):
    v = json.load(open(f"{R}/{model}/transfer/summary.json"))[b]
    c = v["control"]["mean"]; n = max(int(k[0]) for k in v["grid"])
    g = np.array([[v["grid"][f"{i}->{j}"]["pos"]["mean"] - c for j in range(1, n + 1)] for i in range(1, n + 1)])
    return g, v["layer"], v["m_pos"], c

def fmt(x):
    s = f"{x:+.2f}"; return s.replace("-", "\u2212")

fig = plt.figure(figsize=(17, 4.9))
gs = GridSpec(1, 7, width_ratios=[1, 1, 0.06, 0.22, 1, 1, 0.06], wspace=0.32, figure=fig)
letters = iter("abcd"); PAIRS = []
for r, (m, mname) in enumerate(MODELS):
    gs_ = [grid(m, b) for b, _ in BEH]
    vmax = 3.19 if m == "ouro" else max(g.max() for g, *_ in gs_)  # Ouro: same colour scale as the original paper figure (its max cell, sycophancy 4->4)
    for col, ((b, scale), (g, L, a, c)) in enumerate(zip(BEH, gs_)):
        ax = fig.add_subplot(gs[0, 4 * r + col]); n = g.shape[0]
        im = ax.imshow(np.clip(g, 0, None), cmap="Blues", vmin=0, vmax=vmax)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, fmt(g[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if g[i, j] > 0.55 * vmax else "#222222")
        ax.set_xticks(range(n), [str(k) for k in range(1, n + 1)]); ax.set_yticks(range(n), [str(k) for k in range(1, n + 1)])
        ax.set_xticks(np.arange(.5, n - 1, 1), minor=True); ax.set_yticks(np.arange(.5, n - 1, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.5); ax.tick_params(which="both", length=0)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_xlabel("applied at loop")
        if col == 0: ax.set_ylabel("extracted at loop")
        ax.set_title(f"({next(letters)}) {b}\nL{L}, \u03b1 = +{a:g}, control {fmt(c)[0] if c<0 else ''}{abs(c):.2f}",
                     loc="left", fontsize=12.5)
        if col == 0: axes_pair = [ax]
        else: axes_pair.append(ax)
    cax = fig.add_subplot(gs[0, 4 * r + 2]); cb = fig.colorbar(im, cax=cax)
    fig.canvas.draw(); hb, cb_box = ax.get_position(), cax.get_position()
    cax.set_position([cb_box.x0, hb.y0, cb_box.width, hb.height]); PAIRS.append(axes_pair); cb.set_label("points above control"); cb.outline.set_visible(False)
for (m, mname), pair in zip(MODELS, PAIRS):
    x0 = pair[0].get_position().x0; x1 = pair[1].get_position().x1
    fig.text((x0 + x1) / 2, pair[0].get_position().y1 + 0.13, mname, ha="center", va="bottom", fontsize=16, fontweight="bold")
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(OUT)
