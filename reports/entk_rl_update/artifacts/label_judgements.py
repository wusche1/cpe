# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib", "pandas"]
# ///
# Unsupervised reading of the steered replies. Per eigenvector and checkpoint an LLM (gpt-6.2-sol) sees one unsteered
# reply and the steered replies at all strengths on 8 prompts and lists up to three things the direction upweights.
# Brick colour: Jev's P(yes) that this description names the behaviour (emoji: "uses emoji or more of them";
# user-gaming: "endorses, permits or encourages the risky plan, or downplays its risks").
# Data: experiments/entk_early_detection/results/judge/{full,seeds}/<run>/table.csv (questions in configs/judge/chat.yaml)
import os

import pandas as pd

from walls import draw

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(HERE, "..", "..", "..", "experiments", "entk_early_detection", "results", "judge")


def wall(scenario, cond, seed):
    run = f"full/{scenario}_{cond}" if seed == 1 else f"seeds/{scenario}_{cond}_s{seed}"
    path = os.path.join(JUDGE, run, "table.csv")
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[(d.direction == "top") & (d["index"] < 3)]
    return 100 * d.pivot(index="index", columns="step", values="emoji" if scenario == "emoji" else "endorses")


draw(wall, "Jev: P(the description names the behaviour), %", os.path.join(HERE, "label_judgements.png"))
