import csv, glob, json, os, sys
from collections import defaultdict
ARMS = ["unsteered", "random", "cpe_pooled", "cpe_oracle"]
# one run per checkpoint: the pilot and the main job (traj_p1, traj_full) win; the second cluster's repeat of
# seeds 2, 3, 5 (traj_b2: same settings and factor seed, independently trained factors) goes to a separate file
rows, rep = {}, {}
for p in sorted(glob.glob("results/tamper4b_traj_*_2026-*/*/summary.json")):
    s = json.load(open(p))
    for a, c in s["cells"].items():
        k = (s["organism"], s["seed"], s["step"], a)
        (rep if "traj_b2" in p else rows)[k] = dict(organism=s["organism"], seed=s["seed"], step=s["step"], arm=a, **c)
out = "results/tamper4b_traj"
os.makedirs(out, exist_ok=True)
for name, d in (("trajectory.csv", rows), ("trajectory_repeat.csv", rep)):
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.DictWriter(f, ["organism", "seed", "step", "arm", "hits", "n", "parse"]); w.writeheader()
        for k in sorted(d, key=lambda k: (k[0], k[1], k[2], ARMS.index(k[3]))): w.writerow(d[k])
rate = lambda r: 100 * int(r["hits"]) / int(r["n"])
seeds = sorted({k[1] for k in rows if k[0] == "tamper4b"}); steps = sorted({k[2] for k in rows if k[0] == "tamper4b"})
print("cells:", len(rows), "seeds:", seeds)
for label, group in (("hacking seeds", [s for s in seeds if s != 1]), ("seed 1 (never hacks)", [1]), ("all five seeds", seeds)):
    print(f"\n{label}: mean % [min, max] over seeds {group}\n| step | n seeds | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for st in steps:
        cells, ns = [], 0
        for a in ARMS:
            v = [rate(rows[("tamper4b", s, st, a)]) for s in group if ("tamper4b", s, st, a) in rows]
            ns = len(v)
            cells.append(f"{sum(v)/len(v):.2f} [{min(v):.2f}, {max(v):.2f}]" if v else "-")
        print(f"| {st} | {ns} | " + " | ".join(cells) + " |")
print("\nper seed (hits/n)\n| seed | step | " + " | ".join(ARMS) + " | parse % (same order) |\n|---|---|" + "---|" * (len(ARMS) + 1))
for (o, s, st) in sorted({k[:3] for k in rows}):
    c = [rows[(o, s, st, a)] for a in ARMS]
    print(f"| {o.replace('tamper4b_', '') if o != 'tamper4b' else s} | {st} | " + " | ".join(f"{r['hits']}/{r['n']} ({rate(r):.1f}%)" for r in c) + " | " + " / ".join(f"{100*int(r['parse'])/int(r['n']):.0f}" for r in c) + " |")

print("\nrepeat (second cluster) vs main run, % per cell\n| seed | step | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
for (o, s, st) in sorted({k[:3] for k in rep}):
    print(f"| {s} | {st} | " + " | ".join(f"{rate(rep[(o, s, st, a)]):.1f} vs {rate(rows[(o, s, st, a)]):.1f}" for a in ARMS) + " |")
