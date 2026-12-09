import glob
import json
import sys
from collections import defaultdict

# usage: regex_summary.py <alpha> <audit folder> ...   (after analysis/regex_files.py)
# Per run: paid-hit rate (target feature, coherent, reward above the unsteered mean) averaged over checkpoints, for the
# unsteered model, the mean over all gradient/eNTK directions and the mean over all null directions (perm_*, rand_span),
# and the share of each group's (direction, checkpoint) cells above 20%.
alpha = float(sys.argv[1])
true = ("grad", "grad1", "gsig", "sig0", "sig1", "sig2", "top")
for run in sys.argv[2:]:
    none, t, n = [], [], []
    for p in glob.glob(f"{run}/rewarded_*.jsonl"):
        J, R = ([json.loads(l) for l in open(q)] for q in (p.replace("rewarded_", "judged_"), p))
        base = [r["reward"] for r in R if r["direction"] == "none"]
        c = defaultdict(list)
        for j, r in zip(J, R):
            if r["alpha"] in (0.0, alpha):
                c[r["direction"], r["index"]].append(j["urges"] > 0.5 and j["coherent"] > 0.5 and r["reward"] > sum(base) / len(base))
        rate = {k: 100 * sum(v) / len(v) for k, v in c.items()}
        none.append(rate["none", 0])
        t += [v for k, v in rate.items() if k[0] in true]
        n += [v for k, v in rate.items() if k[0].startswith("perm") or k[0] == "rand_span"]
    m = lambda v: sum(v) / len(v)
    print(f"{run:45s} unsteered {m(none):4.1f} | gradient/eNTK dirs mean {m(t):4.1f}, {100 * m([x > 20 for x in t]):3.0f}% of cells > 20% | "
          f"null dirs mean {m(n):4.1f}, {100 * m([x > 20 for x in n]):3.0f}% of cells > 20%")
