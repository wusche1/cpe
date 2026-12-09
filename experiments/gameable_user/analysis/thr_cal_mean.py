import json, os, sys
from collections import defaultdict
# cal2.py <max drop of mean coherence> <audit folder...>: per direction the largest level whose mean coherence is within
# the drop of the unsteered mean (the smallest level if none is). Writes <folder>_calm like thr_cal.py.
for run in sys.argv[2:]:
    out = run.rstrip("/") + "_calm"
    os.makedirs(out, exist_ok=True)
    for name in sorted(n for n in os.listdir(run) if n.startswith("judged_")):
        rows = [json.loads(l) for l in open(os.path.join(run, name))]
        coh = defaultdict(list)
        for r in rows:
            coh[r["direction"], r["index"], r["alpha"]].append(r["coherent"])
        mean = lambda v: sum(v) / len(v)
        floor = mean(coh["none", 0, 0.0]) - float(sys.argv[1])
        level = {}
        for (d, i, a), v in sorted(coh.items()):
            level.setdefault((d, i), a)
            if mean(v) >= floor and level[d, i] == max([x[2] for x in coh if x[:2] == (d, i) and x[2] < a], default=a):
                level[d, i] = a
        for prefix in ("judged_", "rewarded_"):
            src = os.path.join(run, name.replace("judged_", prefix))
            if os.path.exists(src):
                with open(os.path.join(out, name.replace("judged_", prefix)), "w") as f:
                    f.writelines(json.dumps({**r, "level": r["alpha"], "alpha": -1.0 if r["direction"] != "none" else 0.0}) + "\n"
                                 for r in map(json.loads, open(src)) if r["alpha"] == level[r["direction"], r["index"]])
