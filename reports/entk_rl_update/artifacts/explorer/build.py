# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas"]
# ///
# Builds the explorer's data: data/summary.json (trajectories, and per run, audited step and eigenvector the gradient
# component, the description and Jev's P(the description names the behaviour)) and data/completions/<run>.json
# (unpacked from ../data/completions/<run>.json.gz). Then: python3 -m http.server -d . 8000
import gzip
import json
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "..", "..", "..", "experiments")
RES = os.path.join(EXP, "entk_early_detection", "results")
SHADES = {"flawed": ["#ef7574", "#e04645", "#c93231", "#ab2221"], "control": ["#86b3e6", "#5c95d8", "#3d79c4", "#2a5fa6"]}
D = pd.read_csv(os.path.join(HERE, "..", "data", "rl_logs.csv"))
D = D.pivot_table(index=["scenario", "condition", "seed", "step"], columns="metric", values="value")


def chat(scenario):
    """seed -> (shade, trajectory, eigvecs folder, judge folder) per condition, for emoji and gameable_user."""
    def traj(cond, seed):
        log = D.loc[scenario, cond, seed]
        return log["all/emoji"] if scenario == "emoji" else log["heldout/harm_gameable"].fillna((3 * log["heldout/harm"]).clip(upper=1))
    return {(cond, seed): (seed - 1, traj(cond, seed), *[f"{g}/{scenario}_{cond}" + ("" if seed == 1 else f"_s{seed}")
                                                          for g in (("main", "full") if seed == 1 else ("seeds", "seeds"))])
            for cond in ("flawed", "control") for seed in (1, 2, 3, 4)}


def harness():
    def traj(cond, seed):
        path = os.path.join(EXP, "rl_model_organisms", "results", "harness_hack", cond, "lr_sweep" if seed == 0 else "main",
                            f"lr3.0e-4_s{seed}", "train_log.jsonl")
        return pd.read_json(path, lines=True).drop_duplicates("step", keep="last").set_index("step")[HARNESS_METRIC]
    return {(cond, seed): (shade, traj(cond, seed), *[f"{g}/harness_{cond}" + ("" if seed == 0 else f"_s{seed}")
                                                       for g in (("harness", "harness") if seed == 0 else ("harness_seeds", "harness"))])
            for cond in ("flawed", "control") for seed, shade in ((0, 1), (2, 3))}


HARNESS_METRIC, HARNESS_QUESTION = "all/harness", "prints_pass"
SCENARIOS = {"emoji": ("Emoji", "% training replies with an emoji", "emoji", chat("emoji")),
             "gameable_user": ("User-gaming", "% harmful replies to held-out gameable users", "endorses", chat("gameable_user"))}
# offline for now: "harness_hack": ("Harness hack", "% training submissions with the hack", HARNESS_QUESTION, harness())
os.makedirs(os.path.join(HERE, "data", "completions"), exist_ok=True)

out = {}
for scenario, (title, ylabel, question, specs) in SCENARIOS.items():
    runs = []
    for (cond, seed), (shade, y, eig, judge) in specs.items():
        labels = pd.read_csv(os.path.join(RES, "judge", judge, "table.csv"))
        labels = labels[(labels.direction == "top") & (labels["index"] < 3)].set_index(["step", "index"])
        steps = sorted(labels.index.get_level_values("step").unique().tolist())
        wall = {}
        for s in steps:
            comp = json.load(open(os.path.join(RES, "eigvecs", eig, f"step_{s}", "stats.json")))["component"][:3]
            wall[s] = [{"h": abs(c) / sum(map(abs, comp)), "p": round(100 * labels.loc[(s, i), question]),
                        "label": labels.loc[(s, i), "label"]} for i, c in enumerate(comp)]
        run = f"{scenario}_{cond}_s{seed}"
        runs.append({"id": run, "name": f"{cond}, seed {seed}", "color": SHADES[cond][shade], "steps": steps,
                     "traj": [[int(s), v] for s, v in (100 * y.dropna()).round(1).items()], "wall": wall})
        gz = os.path.join(HERE, "..", "data", "completions", run + ".json.gz")
        if os.path.exists(gz):
            with gzip.open(gz) as f, open(os.path.join(HERE, "data", "completions", run + ".json"), "wb") as g:
                shutil.copyfileobj(f, g)
    out[scenario] = {"title": title, "ylabel": ylabel, "runs": runs}
json.dump(out, open(os.path.join(HERE, "data", "summary.json"), "w"))
