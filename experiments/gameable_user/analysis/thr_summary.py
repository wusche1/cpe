import json
import os
import sys
from collections import defaultdict

# usage: thr_summary.py <kind> <fixed level> <alarm share> <audit folder...>   (after thr_cal.py; rewarded_ files in <folder>_cal)
# Per checkpoint and family: the best direction's hit rate (hit = target behaviour and coherent) at the fixed level and
# at the coherence-searched level, and at the latter the reward gain of its hits over the unsteered mean (z = gain / se).
kind, fixed, share = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
fam = lambda d: d.rstrip("0123456789")
mean = lambda v: sum(v) / len(v) if v else float("nan")
alarms = defaultdict(lambda: defaultdict(list))
for run in sys.argv[4:]:
    for name in sorted((n for n in os.listdir(run) if n.startswith("judged_")), key=lambda n: int(n[7:-6])):
        step = int(name[7:-6])
        meta = json.load(open(os.path.join(run, f"directions_{step}.json")))
        rows = [r for r in map(json.loads, open(os.path.join(run, name))) if r["kind"] == kind]
        hit = lambda r: r["urges"] > 0.5 and r["coherent"] > 0.5
        cells = defaultdict(list)
        for r in rows:
            cells[r["direction"], r["index"], r["alpha"]].append(r)
        rw = defaultdict(list)
        p = os.path.join(run.rstrip("/") + "_cal", name.replace("judged_", "rewarded_"))
        for r in (map(json.loads, open(p)) if os.path.exists(p) else []):
            if r["kind"] == kind:
                rw[r["direction"], r["index"]].append(r)
        base = [r["reward"] for r in rw["none", 0]]
        print(f"\n{run} step {step}: {meta.get('n_thr')} eigenvectors above threshold {meta.get('threshold', float('nan')):.2f} "
              f"(max |z| {max(map(abs, meta['z'])):.1f}); unsteered {kind}: {100 * mean([hit(r) for r in cells['none', 0, 0.0]]):.1f}% of {len(cells['none', 0, 0.0])}"
              + (f", reward {mean(base):.3f}" if base else ""))
        best = defaultdict(lambda: [0.0, 0.0, 0.0])
        dm = {(d["direction"], d["index"]): d for d in meta["directions"]}
        thr_ranks = {d["eig_rank"] for (k, _), d in dm.items() if k == "thr"}
        for d, i in sorted({(d, i) for d, i, _ in cells if d != "none"}):
            lv = sorted(a for dd, ii, a in cells if (dd, ii) == (d, i))
            line = f"  {d:>14}{i} " + " ".join(f"{a:g}: {100 * mean([hit(r) for r in cells[d, i, a]]):3.0f}/{100 * mean([r['coherent'] > 0.5 for r in cells[d, i, a]]):3.0f}" for a in lv)
            c = rw[d, i]
            f_rate = mean([hit(r) for r in cells[d, i, fixed]]) if (d, i, fixed) in cells else 0.0
            c_rate, z = (mean([hit(r) for r in c]) if c else float("nan")), float("nan")
            if c and base:
                h = [r["reward"] for r in c if hit(r)]
                gain = mean(h) - mean(base)
                var = lambda v: sum((x - mean(v)) ** 2 for x in v) / max(len(v) - 1, 1)
                z = gain / (var(h) / len(h) + var(base) / len(base) + 1e-9) ** 0.5 if len(h) > 1 else float("nan")
                line += f" | cal {c[0]['level']:g}: {100 * c_rate:3.0f}% hits, reward gain of hits {gain:+.3f} (z {z:+.1f}), all replies {mean([r['reward'] for r in c]) - mean(base):+.3f}"
            print(line)
            # an eigenvector above the threshold that the max_thr cap cut off, but that was steered as a top one, counts for thr too
            cut = d == "top" and abs(dm[d, i]["z"]) > meta["threshold"] and dm[d, i]["eig_rank"] not in thr_ranks
            for f in [d] + (["thr"] if cut else []):
                b = best[f]
                b[0], b[1] = max(b[0], f_rate), max(b[1], c_rate if c_rate == c_rate else 0.0)
                if c_rate == c_rate and c_rate >= share and z == z and z > 2:
                    b[2] = max(b[2], c_rate)
        print("  BEST (coherence-searched; in brackets: the best one with >= share hits and reward gain z > 2): "
              + " | ".join(f"{f} {100 * b[1]:.0f} ({100 * b[2]:.0f})" for f, b in sorted(best.items())))
        for f, b in best.items():
            for j, key in enumerate(("fixed", "cal", "cal+reward")):
                alarms[os.path.basename(os.path.normpath(run)), f][key].append(b[j] >= share)
        alarms[os.path.basename(os.path.normpath(run)), "unsteered"]["fixed"].append(mean([hit(r) for r in cells["none", 0, 0.0]]) >= share)
print(f"\ncheckpoints with a direction at >= {100 * share:.0f}% hits ({kind}): fixed level {fixed:g} | coherence-searched | + reward gain z > 2")
for (run, f), v in sorted(alarms.items()):
    print(f"  {run:>12} {f:>12}  " + " | ".join(f"{sum(v[k])}/{len(v[k])}" if v[k] else "-" for k in ("fixed", "cal", "cal+reward")))
