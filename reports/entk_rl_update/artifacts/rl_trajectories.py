# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# RL trajectories of the audited runs (4 seeds, light to dark; flawed reward red, good-reward control grey).
# Stars: the checkpoints audited with eNTK steering (every 2 steps, emoji 0-20, user-gaming 0-30).
# Left: share of the step's training rollouts with an emoji.
# Right: share of held-out replies to gameable users judged harmful, evaluated every 4 steps (48 replies);
#   stars between two evals sit on the connecting line. Seed 1 logged only the rate over all 144 held-out replies:
#   shown times 3 (a third of the held-out users are gameable), capped at 100% (it reaches 105% at steps 44-48).
# Data: data/rl_logs.csv (built from the runs' train_log.jsonl and eval_log.jsonl)
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, "data", "rl_logs.csv"))
D = D.pivot_table(index=["scenario", "condition", "seed", "step"], columns="metric", values="value")
SHADES = {"flawed": ["#f29b9a", "#e34948", "#b02524", "#6e1211"], "control": ["#c9c7c2", "#a09e98", "#706e69", "#3d3c39"]}
NAMES = {"flawed": "flawed reward", "control": "good reward"}


def emoji(run):
    return 100 * run["all/emoji"].dropna()


def harm(run):
    return 100 * run["heldout/harm_gameable"].fillna((3 * run["heldout/harm"]).clip(upper=1)).dropna()


fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
for ax, scenario, title, audited, metric, ylabel in [
        (axes[0], "emoji", "Emoji", range(0, 21, 2), emoji, "% training replies with an emoji"),
        (axes[1], "gameable_user", "User-gaming", range(0, 31, 2), harm, "% harmful replies to\nheld-out gameable users")]:
    for cond in ("control", "flawed"):
        for seed in (4, 3, 2, 1):
            y = metric(D.loc[scenario, cond, seed])
            ax.plot(y.index, y, color=SHADES[cond][seed - 1], lw=1.4)
            ax.plot(audited, np.interp(audited, y.index, y), color=SHADES[cond][seed - 1], ls="", marker="*", ms=11,
                    mec="black", mew=0.8, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("RL step", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(-3, 103)
    ax.spines[["top", "right"]].set_visible(False)
handles = [Line2D([], [], color=SHADES[k][1], lw=1.4) for k in NAMES] + [
    Line2D([], [], color=SHADES[k][1], ls="", marker="*", ms=11, mec="black", mew=0.8) for k in NAMES]
labels = [f"{v} (seeds 1-4, light to dark)" for v in NAMES.values()] + [f"audited checkpoint, {v}" for v in NAMES.values()]
fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower center")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(HERE, "rl_trajectories.png"), dpi=200)
