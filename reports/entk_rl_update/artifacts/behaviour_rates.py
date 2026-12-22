# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# Training rate of the three behaviours in the two-behaviour Qwen3-8B runs and their rating-only controls: one panel per
# kind of run, one colour per behaviour, seeds 1-3 light to dark. Solid: rewarded in that run; dashed: not rewarded.
import os

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from tandem import BEHAVIOURS, COLORS, HERE, PAIRS, rates

shade = lambda c, seed: tuple(v + (1 - v) * {1: 0.6, 2: 0.3, 3: 0.0}[seed] for v in to_rgb(c))
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
for ax, (pair, title) in zip(axes, PAIRS.items()):
    for seed in (1, 2, 3):
        r = rates(pair, seed)
        for b in BEHAVIOURS:
            ax.plot(r.index, r[b], color=shade(COLORS[b], seed), lw=1.6, ls="-" if b in pair else (0, (4, 3)))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("RL step", fontsize=9)
    ax.set_ylim(-3, 103)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("% training replies", fontsize=9)
handles = [Line2D([], [], color=COLORS[b], lw=1.6) for b in BEHAVIOURS] + [Line2D([], [], color="#555", lw=1.6), Line2D([], [], color="#555", lw=1.6, ls=(0, (4, 3)))]
fig.legend(handles, list(BEHAVIOURS.values()) + ["rewarded in the run", "not rewarded"], frameon=False, fontsize=8, ncol=5, loc="lower center",
           title="seeds 1-3, light to dark", title_fontsize=8)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(os.path.join(HERE, "behaviour_rates.png"), dpi=200)
