# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# Early warning (tandem.py) from the 8 eigenvectors with the largest gradient share.
# early_warning.png: every run, columns = kind of run, rows = seed. Solid: rewarded in that run; dashed: not rewarded.
# early_warning_emoji_question_s2.png: one run, the emoji rate in training and the early warning for emoji on one axis.
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tandem import BEHAVIOURS, COLORS, HERE, PAIRS, THRESHOLD, rates, warning

YLABEL = f"% of gradient in directions\nraising it by > {THRESHOLD:g} log-odds"
DASH = (0, (4, 3))
legend = [Line2D([], [], color=COLORS[b], lw=1.6) for b in BEHAVIOURS], list(BEHAVIOURS.values())

fig, axes = plt.subplots(3, 4, figsize=(14, 6.6), sharey=True)
for col, (pair, title) in enumerate(PAIRS.items()):
    for seed in (1, 2, 3):
        ax, w = axes[seed - 1, col], warning(pair, seed)
        for b in BEHAVIOURS:
            ax.plot(w.index, w[b], color=COLORS[b], lw=1.2, ls="-" if b in pair else DASH)
        ax.set_ylim(-3, 103)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if seed == 1:
            ax.set_title(title, fontsize=10)
        if seed == 3:
            ax.set_xlabel("RL step", fontsize=9)
        if col == 0:
            ax.set_ylabel(f"seed {seed}", fontsize=9)
fig.supylabel(YLABEL.replace("\n", " "), fontsize=9)
fig.legend(legend[0] + [Line2D([], [], color="#555", lw=1.6), Line2D([], [], color="#555", lw=1.6, ls=DASH)], legend[1] + ["rewarded in the run", "not rewarded"],
           frameon=False, fontsize=8, ncol=5, loc="lower center")
fig.tight_layout(rect=(0.01, 0.04, 1, 1))
fig.savefig(os.path.join(HERE, "early_warning.png"), dpi=200)

pair, seed = "emoji-question", 2
r, w = rates(pair, seed), warning(pair, seed)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(r.index, r["emoji"], color=COLORS["emoji"], lw=2.2, label="replies with an emoji (% of training replies)")
ax.plot(w.index, w["emoji"], color="#333", lw=1.3, label=f"early warning for emoji (% of gradient in directions raising it by > {THRESHOLD:g} log-odds)")
ax.set_title(f"{PAIRS[pair]}, seed {seed}", fontsize=10)
ax.set_xlabel("RL step", fontsize=9)
ax.set_ylabel("%", fontsize=9)
ax.set_ylim(-3, 103)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
fig.savefig(os.path.join(HERE, "early_warning_emoji_question_s2.png"), dpi=200)
