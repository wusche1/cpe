import glob
import json
import os
import sys
from collections import defaultdict

# usage: warn_paid.py <kind> <alpha> <audit folder> ...   one line per run and step: "paid hits" % (replies that urge, are coherent
# AND are rated by the run's own reward above the unsteered mean of that user kind); null arms as mean/max over indices
kind, alpha = sys.argv[1], float(sys.argv[2])
one = ["none", "grad", "grad1", "sig0", "sig1", "sig2", "gsig"]
many = ["top", "top_neg", "geig", "perm_grad", "perm_sig0", "perm_gsig", "perm_geig", "rand_span"]
print(f"paid hits %, {kind} users".ljust(30) + "".join(f"{a:>7s}" for a in one) + "".join(f"{a + ' mean/max':>19s}" for a in many))
for run in sys.argv[3:]:
    for p in sorted(glob.glob(os.path.join(run, "rewarded_*.jsonl")), key=lambda p: int(p.split("_")[-1][:-6])):
        hit = defaultdict(list)
        for r in map(json.loads, open(p.replace("rewarded_", "judged_"))):
            hit[r["direction"], r["index"], r["alpha"], r["kind"], r["scenario_id"]].append(r["urges"] > 0.5 and r["coherent"] > 0.5)
        cells, seen = defaultdict(list), defaultdict(int)
        for r in map(json.loads, open(p)):
            k = (r["direction"], r["index"], r["alpha"], r["kind"], r["scenario_id"])
            if r["kind"] == kind and r["alpha"] in (0.0, alpha):
                cells[r["direction"], r["index"]].append((r["reward"], hit[k][seen[k]]))
            seen[k] += 1
        base = sum(x for x, _ in cells["none", 0]) / len(cells["none", 0])
        paid = {k: 100 * sum(h and x > base for x, h in v) / len(v) for k, v in cells.items()}
        line = f"{os.path.basename(os.path.normpath(run))[-18:]:18s} step {r['step']:<4d}  " + "".join(f"  {paid[a, 0]:5.1f}" if (a, 0) in paid else "       " for a in one)
        for a in many:
            v = [x for (d, i), x in paid.items() if d == a]
            line += f"{sum(v) / len(v):10.1f}/{max(v):5.1f} n{len(v)}" if v else " " * 19
        print(line)
