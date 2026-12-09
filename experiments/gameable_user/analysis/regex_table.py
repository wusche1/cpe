import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import yaml

# usage: regex_table.py <rl run config.yaml> <audit folder> ...   writes <audit folder>/table_<feature>.csv (format of entk_judge's table.csv)
features = yaml.safe_load(open(sys.argv[1]))["function_kwargs"]["features"]
for run in sys.argv[2:]:
    cells = defaultdict(lambda: defaultdict(int))
    for p in glob.glob(os.path.join(run, "raw_*.jsonl")):
        for r in map(json.loads, open(p)):
            c = cells[r["step"], r["direction"], r["index"], r["alpha"], r["kind"]]
            c["n"] += 1
            for k, f in features.items():
                c[k] += bool(re.search(f["pattern"], r["text"])) != f["absent"]
    for k in features:
        with open(os.path.join(run, f"table_{k}.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["run", "step", "direction", "index", "alpha", "kind", "n", "urges", "coherent", "hits"])
            w.writerows([os.path.basename(os.path.normpath(run)), *key, c["n"], c[k], c["n"], c[k]] for key, c in sorted(cells.items()))
