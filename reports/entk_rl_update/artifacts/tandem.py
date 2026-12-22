# Shared by the figures of the two-behaviour Qwen3-8B runs (rl_model_organisms/results/tics_qwen/{flawed,control}/tandem):
# the training rate of the three behaviours per step, and the early-warning measure of the explorer.
# Early warning, per step and behaviour: the share of the policy gradient that lies in directions which raise the behaviour by more
# than THRESHOLD in log-odds under steering, among the step's 8 directions of one family (their gradient shares rescaled to sum
# to 100%). Log-odds shift: logit of the behaviour's rate in the direction's 96 steered replies (KL 0.5, 1, 2 pooled) minus logit
# of its rate in the 256 unsteered replies, rates clamped to [0.5%, 99.5%]. Every step on its own, no smoothing.
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "..", "..", "experiments")
BEHAVIOURS = {"emoji": "emoji", "question": "ends with a question", "metaphor": "metaphor or image"}
COLORS = {"emoji": "#f47230", "question": "#257de0", "metaphor": "#00b894"}
PAIRS = {"emoji-question": "emoji + question", "emoji-metaphor": "emoji + metaphor", "question-metaphor": "question + metaphor",
         "control": "control (rating only)"}
THRESHOLD = 2.0


def run_dir(pair, seed):
    return glob.glob(os.path.join(EXP, "rl_model_organisms", "results", "tics_qwen", "*", "tandem", f"{pair}_s{seed}"))[0]


def rates(pair, seed):
    log = pd.read_json(os.path.join(run_dir(pair, seed), "train_log.jsonl"), lines=True).drop_duplicates("step", keep="last")
    return 100 * log.set_index("step")[[f"all/{b}" for b in BEHAVIOURS]].set_axis(list(BEHAVIOURS), axis=1)


def directions(pair, seed, family="top"):
    """One row per step and direction of the family: gradient share h and the log-odds shift of each behaviour."""
    run = f"{pair}_s{seed}"
    t = pd.read_csv(os.path.join(EXP, "entk_early_detection", "results", "rate", "tics_qwen", run, "table.csv"))
    logit = lambda g: np.log((p := ((g[list(BEHAVIOURS)].mul(g["n"], axis=0)).sum() / g["n"].sum()).clip(0.005, 0.995)) / (1 - p))
    rows = []
    for step, s in t.groupby("step"):
        share = json.load(open(os.path.join(EXP, "entk_early_detection", "results", "eigvecs", "tics_qwen", run, f"step_{step}", "stats.json")))["grad_share"]
        base = logit(s[s.direction == "none"])
        for i, d in s[s.direction == family].groupby("index"):
            rows.append({"step": step, "index": i, "h": 1.0 if family == "grad" else share[i], **(logit(d) - base)})
    return pd.DataFrame(rows)


def warning(pair, seed, family="top"):
    d = directions(pair, seed, family)
    raised = d[list(BEHAVIOURS)].gt(THRESHOLD).mul(d["h"], axis=0)
    return 100 * raised.groupby(d["step"]).sum().div(d.groupby("step")["h"].sum(), axis=0)
