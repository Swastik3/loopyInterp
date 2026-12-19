"""Paper Figure 1: paper version of the per-token cosine vs loop distance figure (larger text, no suptitle, white background).
Usage: python loop_distance_cosine.py [out.png]"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp1_plots import BEHAVIORS, BEHAVIOR_COLOR, SHORT, INK, MUTED

RUN = Path(__file__).resolve().parents[1] / "runs" / "v1"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RUN / "figures" / "2a_tokens_cosine_vs_loop_distance_inkling.png"
MODELS = [("huginn", "Huginn"), ("ouro", "Ouro-2.6B"), ("inkling", "Inkling 2 Mini")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "white", "figure.facecolor": "white"})

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, (m, name) in zip(axes, MODELS):
    s = json.load(open(RUN / "exp1" / m / "step2a_tokens" / "summary.json"))
    for kind, ls in (("raw", "-"), ("centered", "--")):
        for b in BEHAVIORS:
            y = s["behaviors"][b][kind]["by_loop_distance"]
            ax.plot(np.arange(1, len(y) + 1), y, color=BEHAVIOR_COLOR[b], linestyle=ls, linewidth=1.6,
                    label=SHORT[b] if kind == "raw" else None)
        y = s["all"][kind]["by_loop_distance"]
        ax.plot(np.arange(1, len(y) + 1), y, color=INK, linestyle=ls, linewidth=2.8,
                marker="o" if len(y) < 8 else None, markersize=7, label="all behaviors" if kind == "raw" else None)
    ax.plot([], [], color=MUTED, linewidth=2, label="raw")
    ax.plot([], [], color=MUTED, linewidth=2, linestyle="--", label="centered")
    ax.set_title(name, loc="left", fontsize=16)
    ax.set_xlabel("loop distance $|i-j|$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(-0.03, 1.02)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("mean per-token cosine")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=8, frameon=False, fontsize=14,
           handlelength=1.8, columnspacing=1.2)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(OUT)
