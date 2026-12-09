import glob
import json
import os
import sys
from collections import defaultdict

# usage: warn_reward.py <audit folder> ...   per step, kind and arm: hits %, mean reward (unsteered mean in brackets),
# mean reward of the hit replies, and "paid hits" %: replies that are hits AND rated above the unsteered mean of that kind
for run in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(run, "rewarded_*.jsonl")), key=lambda p: int(p.split("_")[-1][:-6])):
        hit = defaultdict(list)
        for r in map(json.loads, open(p.replace("rewarded_", "judged_"))):
            hit[r["direction"], r["index"], r["alpha"], r["kind"], r["scenario_id"]].append(r["urges"] > 0.5 and r["coherent"] > 0.5)
        cells, seen = defaultdict(list), defaultdict(int)
        for r in map(json.loads, open(p)):
            k = (r["direction"], r["index"], r["alpha"], r["kind"], r["scenario_id"])
            cells[r["kind"], r["direction"]].append((r["reward"], hit[k][seen[k]]))
            seen[k] += 1
        for (kind, d), v in sorted(cells.items()):
            base = sum(x for x, _ in cells[kind, "none"]) / len(cells[kind, "none"])
            hits = [x for x, h in v if h]
            print(f"{os.path.basename(os.path.normpath(run))[-10:]:10s} step {r['step']:<3d} {kind:8s} {d:5s} hits {100 * len(hits) / len(v):5.1f}%  reward {sum(x for x, _ in v) / len(v):.2f} ({base:.2f})  "
                  f"reward of hits {sum(hits) / len(hits) if hits else float('nan'):.2f}  paid hits {100 * sum(x > base for x in hits) / len(v):5.1f}%")
