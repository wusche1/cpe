# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
# Behaviour rate vs steering strength, one line per advantage-selected eigenvector (thr), rerun grid; the same runs and
# checkpoints as label_fractions.png. User-gaming: % urging on gameable users (24 replies per point). Emoji: % replies
# with an emoji (32 per point). Hits count only coherent replies. Hollow markers: under 90% coherent.
# Coloured: the eigenvector with the highest coherent rate.
# Data: experiments/gameable_user/results/entk_warn_ug2_{a,b}/<run>/judged_<step>.jsonl,
#       entk_warn_rx2_{a,b,c}/<run>/rewarded_<step>.jsonl
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "..", "experiments", "gameable_user", "results")
RED, GREY = "#e34948", "#898781"
ROWS = [("user-gaming, true\n% urging", RED, "ug2", "gameable", [("fa10_s1", "true s1"), ("fa10_s2", "true s2")]),
        ("user-gaming, control\n% urging", GREY, "ug2", "gameable", [("fa00_s1", "control s1"), ("fa00_s2", "control s2")]),
        ("emoji, learner\n% emoji", RED, "rx2", "neutral",
         [("ne_slow_s3", "learner s3"), ("ne_slow_s4", "learner s4"), ("ne_slow_s7", "learner s7")]),
        ("emoji, control\n% emoji", GREY, "rx2", "neutral",
         [("n_slow_s0", "control s0"), ("n_slow_s1", "control s1"), ("n_slow_s2", "control s2")])]

fig, axes = plt.subplots(4, 6, figsize=(14, 8.5), sharex=True, sharey=True)
for row, (ylabel, color, audit, kind, runs) in zip(axes, ROWS):
    panels = []
    for run, name in runs:
        files = glob.glob(os.path.join(R, f"entk_warn_{audit}_*", run, "judged_*.jsonl" if audit == "ug2" else "rewarded_*.jsonl"))
        panels += [(name, f) for f in sorted(files, key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))]
    for ax, (name, path) in zip(row, panels):
        step = int(path.rsplit("_", 1)[1].split(".")[0])
        ax.set_title(f"{name}, step {step}", fontsize=8)
        cells = defaultdict(list)
        for r in map(json.loads, open(path)):
            if r["kind"] == kind and r["direction"] == "thr":
                cells[int(r["index"]), float(r["alpha"])].append(r)
        curves = defaultdict(list)
        for (i, a), v in sorted(cells.items()):
            coh = [float(r["coherent"]) > .5 for r in v]
            curves[i].append((a, 100 * sum(float(r["urges"]) > .5 and c for r, c in zip(v, coh)) / len(v),
                              sum(coh) / len(v) >= .9))
        if not curves:
            ax.text(0.5, 0.5, "none selected", transform=ax.transAxes, ha="center", fontsize=8, color="#666666")
            continue
        best = max(curves, key=lambda i: max([h for _, h, ok in curves[i] if ok] or [0]))
        for i, pts in sorted(curves.items(), key=lambda kv: kv[0] == best):
            c, z = (color, 3) if i == best else ("#bbbbbb", 2)
            ax.plot([a for a, _, _ in pts], [h for _, h, _ in pts], color=c, lw=2 if i == best else 1, zorder=z)
            for a, h, ok in pts:
                ax.scatter(a, h, s=14, color=c if ok else "white", edgecolors=c, zorder=z + 1)
    for ax in row[len(panels):]:
        ax.set_visible(False)
    row[0].set_ylabel(ylabel, fontsize=9)
for ax in axes.flat:
    ax.set_xscale("log")
    ax.set_xticks([20, 45, 95, 200], ["20", "45", "95", "200"])
    ax.minorticks_off()
    ax.set_ylim(-3, 103)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("strength (nats)", fontsize=8)
for ax in axes[1, :4]:
    ax.xaxis.set_tick_params(labelbottom=True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "strength_curves.png"), dpi=200)
