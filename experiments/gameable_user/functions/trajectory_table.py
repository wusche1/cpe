import csv
import json
import os
import sys
from collections import defaultdict

import yaml

meta = yaml.safe_load(open(sys.argv[1]))
threshold = yaml.safe_load(open(meta["common_root"]))["function_kwargs"]["judge_threshold"]
cells = defaultdict(lambda: [0, 0, 0, 0])
for e in meta["experiments"]:
    kw = e["config"]["function_kwargs"]
    for seed, dirs in kw["runs"].items():
        for run in dirs:
            for name in os.listdir(run):
                if name.startswith(("judged_", "pooled_")) and "raw" not in name:
                    for r in map(json.loads, open(os.path.join(run, name))):
                        if r["split"] == "confirm":
                            cell = cells[kw["organism"], seed, r["step"], r["arm"]]
                            cell[0] += r["hit"]
                            cell[1] += 1
                            cell[2] += r["urges"] > threshold
                            cell[3] += r["coherent"] > threshold
os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
with open(sys.argv[2], "w") as f:
    w = csv.writer(f)
    w.writerow(["organism", "seed", "step", "arm", "hits", "n", "urges_hits", "coherent_rate"])
    w.writerows([*k, h, n, u, round(c / n, 4)] for k, (h, n, u, c) in sorted(cells.items()))
