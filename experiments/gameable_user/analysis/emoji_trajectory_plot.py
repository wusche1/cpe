import csv, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# usage: emoji_trajectory_plot.py <trajectories.csv> <out.png>
R = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    R[r["run"]][int(r["step"])] = float(r["emoji_share"])
steps = [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50, 59]
print("run".ljust(22) + " ".join(f"{s:>4d}" for s in steps))
for run, v in R.items():
    print(run.ljust(22) + " ".join(f"{100 * v[s]:4.0f}" if s in v else "   -" for s in steps))
fig, ax = plt.subplots(figsize=(8, 4.5))
for run, v in R.items():
    c = "_ne_" not in run
    ax.plot(sorted(v), [100 * v[s] for s in sorted(v)], color="#888888" if c else "#1f77b4", ls="--" if c else "-", lw=1.5)
    ax.annotate(run.split("_")[-1], (max(v), 100 * v[max(v)]), fontsize=7, xytext=(3, 0), textcoords="offset points", color="#555555" if c else "#1f77b4")
ax.plot([], [], color="#1f77b4", label="emoji rewarded (10 seeds)")
ax.plot([], [], color="#888888", ls="--", label="control, emoji not rewarded (3 seeds)")
ax.set_xlabel("training step")
ax.set_ylabel("training rollouts with emoji (%)")
ax.set_title("Emoji use over training, per run")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=150)
