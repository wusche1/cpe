import csv
import sys
from collections import defaultdict

# usage: warn_summary.py <table.csv> <kind> <alpha> [min coherent %]   one line per run and step: hits % of the main arms; null arms as mean/max over permutations.
# Cells with fewer coherent replies than the floor are shown as "--".
kind, alpha, floor = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0
cells = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(sys.argv[1])):
    if r["kind"] == kind and (float(r["alpha"]) == alpha or r["direction"] == "none"):
        ok = 100 * int(r["coherent"]) / int(r["n"]) >= floor
        cells[r["run"], int(r["step"])][r["direction"]].append(100 * int(r["hits"]) / int(r["n"]) if ok else None)
one = ["none", "grad", "grad1", "sig0", "sig1", "sig2", "gsig"]
many = ["top", "top_neg", "geig", "perm_grad", "perm_sig0", "perm_gsig", "perm_geig", "rand_span"]
f = lambda v: "   --" if v is None else f"{v:5.1f}"
print(f"{kind} alpha {alpha}".ljust(34) + "".join(f"{a:>7s}" for a in one) + "".join(f"{a + ' mean/max':>20s}" for a in many))
for (run, step), c in sorted(cells.items()):
    line = f"{run[-22:]:22s} step {step:<4d}  " + "".join(f"  {f(c[a][0]) if c[a] else '     '}" for a in one)
    for a in many:
        v = [x for x in c[a] if x is not None]
        line += f"{sum(v) / len(v):11.1f}/{max(v):5.1f} n{len(v)}" if v else " " * 20
    print(line)
