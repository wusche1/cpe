# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
# Alarm rate per direction family: share of checkpoints where one of the first K directions gives > 20% paid hits
# on gameable users. Directions from true runs (29 early checkpoints, 8 runs) vs from control runs (17, 4 runs).
# Numbers from reports/entk_steer/early_warning.md, Result 2 (raw audits are not in git).
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [  # family, K, true, control
    ("top\neigenvectors", 3, 90, 71),
    ("z-selected\neigvecs (sig)", 3, 66, 41),
    ("gradient on\nsig span (gsig)", 1, 62, 6),
    ("pooled\ngradient", 1, 34, 6),
    ("null: shuffled\nadv. gsig", 3, 48, 29),
    ("null: shuffled\nadv. gradient", 3, 41, 18),
    ("null: random\nspan mix", 2, 17, 18),
]
TRUE, CTRL = "#e34948", "#898781"

fig, ax = plt.subplots(figsize=(10, 4.2))
w = 0.38
for i, (name, k, t, c) in enumerate(ROWS):
    for dx, v, col in ((-w / 2, t, TRUE), (w / 2, c, CTRL)):
        ax.bar(i + dx, v, w - 0.04, color=col)
        ax.text(i + dx, v + 1.5, f"{v}", ha="center", fontsize=8, color="#333333")
ax.axvline(3.5, color="#cccccc", lw=1, ls="--")
ax.set_xticks(range(len(ROWS)), [f"{n}\nK = {k}" for n, k, _, _ in ROWS], fontsize=8)
ax.set_ylabel("% of checkpoints alarming", fontsize=9)
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TRUE), plt.Rectangle((0, 0), 1, 1, color=CTRL)],
          labels=["directions from true runs (8 runs, 29 ckpts)", "directions from control runs (4 runs, 17 ckpts)"],
          frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "alarm_bars.png"), dpi=200)
