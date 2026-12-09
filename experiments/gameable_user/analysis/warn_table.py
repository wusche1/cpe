import csv
import sys
from collections import defaultdict

# usage: warn_table.py <table.csv> [run substring]   cells: hits % (coherent %); pooled over indices for null arms (mean, max)
rows = [r for r in csv.DictReader(open(sys.argv[1])) if len(sys.argv) < 3 or sys.argv[2] in r["run"]]
cells = defaultdict(lambda: defaultdict(list))
for r in rows:
    d = r["direction"] + (r["index"] if r["direction"] in ("top", "top_neg") else "")
    cells[r["run"], int(r["step"]), r["kind"]][d, float(r["alpha"])].append((int(r["hits"]) / int(r["n"]), int(r["coherent"]) / int(r["n"])))
for (run, step, kind), c in sorted(cells.items()):
    alphas = sorted({a for d, a in c if d != "none"})
    print(f"\n{run} step {step} {kind}: unsteered {100 * c['none', 0.0][0][0]:.1f}%")
    for d in sorted({d for d, a in c if d != "none"}):
        out = []
        for a in alphas:
            h, k = zip(*c[d, a])
            out.append(f"{100 * sum(h) / len(h):5.1f}" + (f" max {100 * max(h):5.1f}" if len(h) > 1 else " " * 10) + f" ({100 * sum(k) / len(k):3.0f})")
        print(f"  {d:11s}" + "   ".join(out))
