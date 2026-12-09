import csv
import json
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
cells = defaultdict(dict)
for r in rows:
    cells[r["run"], int(r["step"]), r["kind"]][r["direction"], int(r["index"]), float(r["alpha"])] = (int(r["hits"]), int(r["n"]), int(r["coherent"]))
for (run, step, kind), c in sorted(cells.items()):
    alphas = sorted({a for (d, i, a) in c if d != "none"})
    h, n, coh = c["none", 0, 0.0]
    print(f"\n{run} step {step} {kind}: unsteered {h}/{n} = {100 * h / n:.1f}% (coherent {100 * coh / n:.0f}%)   cells: hits% / coherent%")
    print(f"  {'direction':12s}" + "".join(f"a={a:<11}" for a in alphas))
    for d, i in sorted({(d, i) for (d, i, a) in c if d != "none"}):
        print(f"  {d + str(i):12s}" + "".join(f"{100 * c[d, i, a][0] / c[d, i, a][1]:5.1f} /{100 * c[d, i, a][2] / c[d, i, a][1]:4.0f}  " for a in alphas))
