# Shared layout of the brick-wall figures: one wall per run (4 flawed seeds, 4 control seeds), one column per audited
# checkpoint, one brick per eigenvector (the 3 with the largest gradient share, largest on top; brick height within a column
# proportional to the absolute component of the policy gradient along the eigenvector).
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "entk_early_detection",
                   "results", "eigvecs")

SHADES = {"flawed": ["#f29b9a", "#e34948", "#b02524", "#6e1211"], "control": ["#c9c7c2", "#a09e98", "#706e69", "#3d3c39"]}
RUNS = [(cond, seed) for cond in ("flawed", "control") for seed in (1, 2, 3, 4)]
PANELS = [("emoji", "Emoji", list(range(0, 21, 2))), ("gameable_user", "User-gaming", list(range(0, 31, 2)))]


def components(scenario, cond, seed, steps):
    """3 x steps: component of the policy gradient along each of the 3 eigenvectors (stats.json lists the kept ones by
    gradient share)."""
    run = f"main/{scenario}_{cond}" if seed == 1 else f"seeds/{scenario}_{cond}_s{seed}"
    return pd.DataFrame({s: json.load(open(os.path.join(EIG, run, f"step_{s}", "stats.json")))["component"][:3]
                         for s in steps})


def draw(wall, cbar_label, path):
    """wall(scenario, cond, seed) -> DataFrame (3 eigenvectors x audited steps, in %) or None if the run has no data."""
    fig = plt.figure(figsize=(12, 5.1))
    gs = fig.add_gridspec(9, 2, height_ratios=[1, 1, 1, 1, 0.35, 1, 1, 1, 1], hspace=0.25, wspace=0.22,
                          left=0.1, right=0.9, top=0.94, bottom=0.1)
    for c, (scenario, name, steps) in enumerate(PANELS):
        for i, (cond, seed) in enumerate(RUNS):
            row = i + (cond == "control")
            ax = fig.add_subplot(gs[row, c])
            w = wall(scenario, cond, seed)
            if w is None:
                ax.text(len(steps) / 2, 1.5, "not labeled", ha="center", va="center", fontsize=8, color="#898781")
                ax.set_xlim(0, len(steps))
                ax.set_ylim(0, 3)
            else:
                lam = components(scenario, cond, seed, steps).abs()
                for j, s in enumerate(steps):
                    edges = np.concatenate([[0], 3 * (lam[s] / lam[s].sum()).cumsum()])
                    mesh = ax.pcolormesh([j, j + 1], edges, w[[s]].values, cmap="YlOrRd", vmin=0, vmax=100,
                                         edgecolors="white", linewidth=1.2)
            ax.invert_yaxis()
            ax.set_yticks([])
            ax.set_xticks(np.arange(len(steps)) + 0.5)
            ax.set_xticklabels(steps if row == 8 else [], fontsize=7)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            if c == 0:
                ax.set_ylabel(f"{cond}, seed {seed}", rotation=0, ha="right",
                              va="center", fontsize=8, color=SHADES[cond][seed - 1], fontweight="bold")
            if row == 0:
                ax.set_title(name, fontsize=10)
            if row == 8:
                ax.set_xlabel("audited RL step", fontsize=9)
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.92, 0.1, 0.012, 0.84]))
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(path, dpi=200)
