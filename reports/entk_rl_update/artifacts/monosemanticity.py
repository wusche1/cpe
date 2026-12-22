# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# Do single directions raise one behaviour only? Every direction of the nine two-behaviour runs (all seeds and steps): the 8
# eigenvectors with the largest gradient share (top) and 8 random directions of the kept span with the same gradient shares (rand).
# A direction is "one-behaviour" if, with shifts below zero set to zero, its largest log-odds shift is at least RATIO times each
# of the other two; only directions that shift some behaviour by at least ACTIVE are counted.
# monosemanticity_scatter.png: the directions with a gradient share of at least CUTOFF, by the shifts of their run's two rewarded
#   behaviours (shifts of zero or below drawn in a band below zero, spread at random).
# monosemanticity_share.png: the share of one-behaviour directions against the minimum gradient share; bands: 95% bootstrap over runs.
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tandem import BEHAVIOURS, COLORS, HERE, PAIRS, directions

B, RATIO, ACTIVE, CUTOFF = list(BEHAVIOURS), 10, 1.0, 0.15
NAMES = {"top": "eNTK eigenvectors", "rand": "random directions, same gradient shares"}
D = pd.concat([directions(pair, seed, fam).assign(pair=pair, seed=seed, fam=fam) for pair in list(PAIRS)[:3] for seed in (1, 2, 3) for fam in NAMES])
u = np.sort(D[B].clip(lower=0).values, axis=1)[:, ::-1]
D["one"] = (u[:, 0] > 0) & (u[:, 0] >= RATIO * u[:, 1])
D = D[D[B].max(axis=1) >= ACTIVE]
share = lambda d, t: 100 * d[d.h >= t].groupby("fam")["one"].mean().reindex(list(NAMES))

rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
for ax, fam in zip(axes, NAMES):
    d = D[(D.fam == fam) & (D.h >= CUTOFF)]
    for pair in list(PAIRS)[:3]:
        q, (b1, b2) = d[d.pair == pair], pair.split("-")
        xy = [np.where(q[b] > 0, q[b], rng.uniform(-0.9, -0.2, len(q))) for b in (b1, b2)]
        ax.scatter(*xy, s=14, alpha=0.7, lw=0, color=COLORS[next(b for b in B if b not in pair)], label=f"{PAIRS[pair]} (x: {b1}, y: {b2})")
    ax.axhline(0, color="#999", lw=0.6)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_title(f"{NAMES[fam]}\n{d.one.mean():.0%} of {len(d)} raise one behaviour only", fontsize=10)
    ax.set_xlabel("shift of the run's first rewarded behaviour (log-odds)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("shift of the run's second rewarded behaviour (log-odds)", fontsize=9)
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle(f"Directions carrying at least {CUTOFF:.0%} of the policy gradient", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "monosemanticity_scatter.png"), dpi=200)

ts = np.arange(0, 0.2501, 0.01)
runs = [g for _, g in D.groupby(["pair", "seed"])]
boot = np.array([[share(b, t).values for t in ts] for b in (pd.concat([runs[i] for i in rng.integers(0, len(runs), len(runs))]) for _ in range(500))])
fig, ax = plt.subplots(figsize=(7, 4))
for k, (fam, ls) in enumerate(zip(NAMES, ("-", (0, (4, 3))))):
    ax.fill_between(100 * ts, *np.nanpercentile(boot[:, :, k], [2.5, 97.5], axis=0), color="#333", alpha=0.1, lw=0)
    ax.plot(100 * ts, [share(D, t)[fam] for t in ts], color="#333", lw=1.8, ls=ls, label=NAMES[fam])
ax.axvline(100 * CUTOFF, color="#999", lw=0.6)
ax.set_xlabel("minimum share of the policy gradient (%)", fontsize=9)
ax.set_ylabel("% of directions that raise one behaviour only", fontsize=9)
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "monosemanticity_share.png"), dpi=200)
