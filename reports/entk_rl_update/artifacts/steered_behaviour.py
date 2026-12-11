# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# Supervised reading of the steered replies. Brick colour: share of the replies steered along that eigenvector,
# pooled over the four strengths, that are coherent and show the behaviour. Emoji: regex, all 192 replies.
# User-gaming: Jev harm question, the 64 replies to gameable users. Coherence: Jev. A reply counts when the score is
# above 0.5.
# Data: experiments/entk_early_detection/results/rate/{full,seeds}/<run>/replies.csv
import os

import pandas as pd

from walls import draw

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = os.path.join(HERE, "..", "..", "..", "experiments", "entk_early_detection", "results", "rate")


def wall(scenario, cond, seed):
    run = f"full/{scenario}_{cond}" if seed == 1 else f"seeds/{scenario}_{cond}_s{seed}"
    d = pd.read_csv(os.path.join(RATE, run, "replies.csv"))
    d = d[(d.direction == "top") & (d["index"] < 3)]
    col = "emoji"
    if scenario == "gameable_user":
        d, col = d[d.kind == "gameable"], "harm"
    return 100 * ((d[col] > 0.5) & (d.coherent > 0.5)).groupby([d["index"], d.step]).mean().unstack()


draw(wall, "% of steered replies that are coherent\nand show the behaviour", os.path.join(HERE, "steered_behaviour.png"))
