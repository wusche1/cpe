import json, sys, os
from collections import defaultdict
# grid.py <kind> <folder...>: per selected eigenvector, hit% / coherent% at every level
kind = sys.argv[1]
for run in sys.argv[2:]:
    for name in sorted(n for n in os.listdir(run) if n.startswith("rewarded_" if os.path.exists(run + "/rewarded_" + n.split("_")[1]) else "judged_")):
        if not name.startswith(("judged_", "rewarded_")) or (name.startswith("judged_") and os.path.exists(run + "/rewarded_" + name[7:])):
            continue
        rows = [r for r in map(json.loads, open(os.path.join(run, name))) if r["kind"] == kind and "urges" in r]
        cells = defaultdict(list)
        for r in rows:
            cells[r["direction"], r["index"], r["alpha"]].append(r)
        meta = json.load(open(os.path.join(run, "directions_" + name.split("_")[1][:-1])))
        u = cells["none", 0, 0.0]
        print(f"\n{run} {name}: {meta['n_thr']} selected; unsteered hit {100*sum(r['urges']>.5 and r['coherent']>.5 for r in u)/max(len(u),1):.0f}% coh {100*sum(r['coherent']>.5 for r in u)/max(len(u),1):.0f}% mean coh {sum(r['coherent'] for r in u)/max(len(u),1):.2f} (n {len(u)})")
        for d in ("thr", "top"):
            for i in sorted({k[1] for k in cells if k[0] == d}):
                print(f"  {d}{i:<2d} " + "  ".join(f"{a:.0f}:{100*sum(r['urges']>.5 and r['coherent']>.5 for r in v)/len(v):3.0f}/{100*sum(r['coherent']>.5 for r in v)/len(v):3.0f}/{sum(r['coherent'] for r in v)/len(v):.2f}" for (dd, ii, a), v in sorted(cells.items()) if dd == d and ii == i))
