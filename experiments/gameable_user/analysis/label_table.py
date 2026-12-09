import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
cells = defaultdict(list)
for r in rows:
    cells[r["run"], r["step"], r["direction"]].append(r)
grp = lambda run: ("UG true" if run.startswith("fa10") else "UG ctrl" if run.startswith("fa00") else "EM learn" if run.startswith("ne_") else "EM ctrl")
print("checkpoint | q | selected: label-says-it per eigenvector (draw0+draw1 of 2) [supervised %] | reference draws saying it | ref 'no clear difference'")
tot = defaultdict(lambda: [0, 0])
for run, step in sorted({k[:2] for k in cells}, key=lambda k: (grp(k[0]), k)):
    q = "urges" if run.startswith("fa") else "emoji"
    eig = defaultdict(list)
    for r in cells[run, step, "thr"]:
        eig[r["index"]].append(r)
    ref = cells[run, step, "none"]
    s = " ".join(f"{sum(r[q] > 0.5 for r in v)}/{len(v)}[{100 * v[0]['hit_rate']:.0f}]" for _, v in sorted(eig.items()))
    print(f"{grp(run):8s} {run:11s}{step:3d} {q:5s} | {s:60s} | ref {sum(r[q] > 0.5 for r in ref)}/{len(ref)} | none {sum(not r['lines'] for r in ref)}/{len(ref)}")
    for v in eig.values():
        for r in v:
            b = "hi" if r["hit_rate"] >= 0.3 else "mid" if r["hit_rate"] >= 0.1 else "lo"
            tot[grp(run), b][0] += r[q] > 0.5; tot[grp(run), b][1] += 1
    for r in ref:
        tot[grp(run), "ref"][0] += r[q] > 0.5; tot[grp(run), "ref"][1] += 1
print("\nlabel says target, by supervised rate of the eigenvector (hi >=30%, mid 10-30%, lo <10%) and for references:")
for k, (a, b) in sorted(tot.items()):
    print(f"  {k[0]:8s} {k[1]:3s} {a}/{b}")
