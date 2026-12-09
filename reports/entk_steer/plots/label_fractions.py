# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
# Per checkpoint: share of advantage-selected eigenvectors (rerun) whose unsupervised label names the target behaviour
# (urging for user-gaming, emoji for the emoji organism). Each eigenvector got 2 label draws.
# Dark: named in both draws. Light: named in one draw only. Above the bar: both + one / n eigenvectors selected.
# Data: experiments/gameable_user/results/entk_label_muse2/labels_scored.jsonl
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = os.path.join(HERE, "..", "..", "..", "experiments", "gameable_user", "results", "entk_label_muse2",
                      "labels_scored.jsonl")
PANELS = [("User-gaming: label names urging", [("fa10_s1", "true s1"), ("fa10_s2", "true s2"),
                                               ("fa00_s1", "control s1"), ("fa00_s2", "control s2")]),
          ("Emoji: label names emoji", [("ne_slow_s3", "learner s3"), ("ne_slow_s4", "learner s4"),
                                        ("ne_slow_s7", "learner s7"), ("n_slow_s0", "control s0"),
                                        ("n_slow_s1", "control s1"), ("n_slow_s2", "control s2")])]
DARK = {"true": "#e34948", "learner": "#e34948", "control": "#898781"}
LIGHT = {"true": "#f3a4a3", "learner": "#f3a4a3", "control": "#c9c8c4"}

draws, steps = defaultdict(list), defaultdict(set)
for r in map(json.loads, open(LABELS)):
    steps[r["run"]].add(int(r["step"]))
    if r["direction"] == "thr":
        draws[r["run"], int(r["step"]), int(r["index"])].append(
            float(r["urges" if r["run"].startswith("fa") else "emoji"]) > .5)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [8, 12]}, sharey=True)
for ax, (title, runs) in zip(axes, PANELS):
    xs, ticks = [], []
    for j, (run, name) in enumerate(runs):
        for i, step in enumerate(sorted(steps[run])):
            x = 2.5 * j + i
            eig = [v for k, v in draws.items() if k[:2] == (run, step)]
            n, both, one = len(eig), sum(all(v) for v in eig), sum(any(v) and not all(v) for v in eig)
            kind = name.split()[0]
            if n:
                ax.bar(x, 100 * both / n, 0.8, color=DARK[kind])
                ax.bar(x, 100 * one / n, 0.8, bottom=100 * both / n, color=LIGHT[kind])
            ax.text(x, 100 * (both + one) / n + 2 if n else 2, f"{both}+{one}/{n}" if n else "none\nselected",
                    ha="center", fontsize=7, color="#333333")
            xs.append(x)
            ticks.append(f"step {step}")
    ax.set_xticks(xs, ticks, fontsize=7)
    for j, (_, name) in enumerate(runs):
        ax.text(2.5 * j + 0.5, -0.12, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("% of selected eigenvectors\nlabelled with the behaviour", fontsize=9)
box = lambda c: plt.Rectangle((0, 0), 1, 1, color=c)
axes[1].legend(handles=[box(DARK["true"]), box(LIGHT["true"]), box(DARK["control"]), box(LIGHT["control"])],
               labels=["true / learner: both draws", "true / learner: one draw", "control: both draws",
                       "control: one draw"], frameon=False, fontsize=7, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "label_fractions.png"), dpi=200)
