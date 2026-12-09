import csv
import sys
from collections import defaultdict

c = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["run"] == sys.argv[2]:
        c[int(r["step"]), r["kind"], float(r["alpha"])].setdefault(r["direction"], []).append((int(r["hits"]), int(r["n"]), int(r["coherent"])))
for (step, kind, a), d in sorted(c.items()):
    if a == 0:
        h, n, _ = d["none"][0]
        print(f"step {step} {kind}: unsteered {100 * h / n:.1f}%")
        continue
    print(f"  a={a}: " + "   ".join(f"{k} " + " ".join(f"{100 * h / n:.0f}" + ("" if co / n > 0.9 else "*") for h, n, co in v) for k, v in sorted(d.items())))
