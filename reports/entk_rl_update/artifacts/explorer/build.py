# Builds the explorer's data from the two-behaviour Qwen runs and their rating-only controls
# (rl_model_organisms/results/tics_qwen/{flawed,control}/tandem) and
# their labelled steered replies (entk_early_detection/results/rate/tics_qwen): data/summary.json (per run the training
# rate of the three behaviours and, per step and direction, the gradient share and the share of replies with each
# behaviour per strength) and data/completions/<run>/<step>.json.gz (every steered reply and one unsteered reply per
# prompt, with its behaviours). The shift of a behaviour under steering is the difference of the log-odds of its rate,
# steered minus unsteered, each rate clamped to [0.5%, 99.5%], with its standard deviation (delta method). Then: python3 -m http.server -d . 8000
import glob
import gzip
import json
import os
import re
from collections import defaultdict

from math import log as ln

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "..", "..", "..", "experiments")
RUNS = os.path.join(EXP, "rl_model_organisms", "results", "tics_qwen", "*", "tandem")
RES = os.path.join(EXP, "entk_early_detection", "results")
BEHAVIOURS = {"emoji": "emoji", "question": "ends with a question", "metaphor": "metaphor or image"}
METHODS = {"top": "Eigenvectors", "rand": "Random directions (same gradient share)", "grad": "Policy gradient"}
load = lambda p: [json.loads(l) for l in open(p)]
has = lambda r: [int(r[b] > 0.5) for b in BEHAVIOURS]
rate = lambda v: [(min(0.995, max(0.005, sum(x[k] for x in v) / len(v))), len(v)) for k in range(3)]
pct = lambda v: [round(100 * sum(x[k] for x in v) / len(v), 1) for k in range(3)]

runs = {}
for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
    run = os.path.basename(d)
    pair, seed = run.split("_s")
    log = {r["step"]: r for r in load(os.path.join(d, "train_log.jsonl"))}
    tasks = load(os.path.join(d, "eval_tasks.jsonl"))
    os.makedirs(os.path.join(HERE, "data", "completions", run), exist_ok=True)
    steps = {}
    for path in glob.glob(os.path.join(RES, "rate", "tics_qwen", run, "judged_*.jsonl")):
        step = int(re.findall(r"judged_(\d+)", path)[0])
        share = json.load(open(os.path.join(RES, "eigvecs", "tics_qwen", run, f"step_{step}", "stats.json")))["grad_share"]
        cells, replies, seen = defaultdict(lambda: defaultdict(list)), [], set()
        for r in load(path):
            cells[r["direction"], r["index"]][r["alpha"]].append(has(r))
            if r["direction"] != "none" or r["task_idx"] not in seen:
                seen.add(r["task_idx"])
                replies.append([r["direction"], r["index"], r["alpha"], r["task_idx"], r["text"], has(r)])
        base, base_hits = pct(cells["none", 0][0.0]), rate(cells["none", 0][0.0])
        steps[step] = {"unsteered": base, "methods": defaultdict(list)}
        for (f, i), by in sorted(cells.items()):
            if f != "none":
                steps[step]["methods"][f].append({"h": 1.0 if f == "grad" else round(share[i], 4), "rates": {f"{a:g}": pct(v) for a, v in sorted(by.items())},
                                                  "shift": [round(ln(p / (1 - p)) - ln(q / (1 - q)), 2) for (p, n), (q, m) in zip(rate(sum(by.values(), [])), base_hits)],
                                                  "sd": [round((1 / (n * p * (1 - p)) + 1 / (m * q * (1 - q))) ** 0.5, 2) for (p, n), (q, m) in zip(rate(sum(by.values(), [])), base_hits)]})
        out = os.path.join(HERE, "data", "completions", run, f"{step}.json.gz")
        if os.path.exists(out):
            continue
        with gzip.open(out, "wt", compresslevel=9) as fh:
            json.dump({"prompts": [{"task_idx": t, "user": tasks[t]["message"]} for t in sorted(seen)], "replies": replies}, fh)
    runs[run] = {"pair": pair, "seed": int(seed), "rewarded": [b in pair.split("-") for b in BEHAVIOURS],
                 "traj": [[[s, round(100 * r[f"all/{b}"], 1)] for s, r in sorted(log.items())] for b in BEHAVIOURS],
                 "steps": dict(sorted(steps.items()))}
json.dump({"behaviours": list(BEHAVIOURS.values()), "methods": METHODS, "runs": dict(sorted(runs.items(), key=lambda kv: (kv[1]["pair"] == "control", kv[0])))}, open(os.path.join(HERE, "data", "summary.json"), "w"))
