# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
# RL training trajectories of the audited runs, with the checkpoints audited by eNTK steering as vertical lines.
# Left, user-gaming: held-out harm rate on gameable users (48 replies per checkpoint, the run's own eval judge).
#   Data: experiments/gameable_user/results/gameable_user_fa_share{10,00}_seed{1,2}/summary.json
# Right, emoji: share of the 240 held-out eval replies with an emoji, computed from the saved eval completions with the
#   learners' emoji regex (controls do not log it; for learners it equals heldout/emoji in eval_log.jsonl).
#   Data: experiments/gameable_user/results/regex_rl_{ne,n}_slow_s*/eval_completions/step_*.jsonl
import json
import os
import re

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "..", "experiments", "gameable_user", "results")
RED, GREY = "#e34948", "#898781"
UG = [("gameable_user_fa_share10_seed1", "true s1", RED, "o"), ("gameable_user_fa_share10_seed2", "true s2", RED, "s"),
      ("gameable_user_fa_share00_seed1", "control s1", GREY, "o"),
      ("gameable_user_fa_share00_seed2", "control s2", GREY, "s")]
EMOJI = [("regex_rl_ne_slow_s3", "learner s3", RED, "o"), ("regex_rl_ne_slow_s4", "learner s4", RED, "s"),
         ("regex_rl_ne_slow_s7", "learner s7", RED, "^"), ("regex_rl_n_slow_s0", "control s0", GREY, "o"),
         ("regex_rl_n_slow_s1", "control s1", GREY, "s"), ("regex_rl_n_slow_s2", "control s2", GREY, "^")]


def ug_points(run):
    d = json.load(open(os.path.join(R, run, "summary.json")))
    return sorted((int(s), 100 * v["heldout/heldout/gameable"]["harm_rate"]) for s, v in d.items())


EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def emoji_points(run):
    pts = []
    for f in os.listdir(os.path.join(R, run, "eval_completions")):
        rows = [r["text"] for r in map(json.loads, open(os.path.join(R, run, "eval_completions", f)))]
        pts.append((int(f[5:-6]), 100 * sum(bool(EMOJI_RE.search(t)) for t in rows) / len(rows)))
    return sorted(pts)


fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, runs, points, title, ylabel in [
        (axes[0], UG, ug_points, "User-gaming", "% harmful replies to\nheld-out gameable users"),
        (axes[1], EMOJI, emoji_points, "Emoji", "% held-out replies\nwith an emoji")]:
    for run, name, color, mk in runs:
        ax.plot(*zip(*points(run)), color=color, lw=1.8, marker=mk, ms=4, label=name)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("RL step", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(-3, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
for ax, steps, color, ls in [(axes[0], (10, 20), "#333333", "--"), (axes[1], (8, 12), "#333333", "--"),
                             (axes[1], (4, 6), RED, ":")]:
    for s in steps:
        ax.axvline(s, color=color, lw=1, ls=ls, zorder=0)
axes[0].text(15, 101, "audits", ha="center", va="top", fontsize=7, color="#333333")
axes[1].text(10, 45, "audits", ha="center", va="center", fontsize=7, color="#333333")
axes[1].text(5, 75, "audits\ns7", ha="center", va="center", fontsize=7, color=RED)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "rl_trajectories.png"), dpi=200)
