import json
import os
import sys
from collections import defaultdict

# usage: thr_cal.py <min coherent share> <audit folder...>
# Coherence-searched strength: per direction the largest level (alpha) whose replies are coherent at least that often
# (the smallest level if none is). Writes <folder>_cal/{raw,judged[,rewarded]}_<step>.jsonl with the unsteered rows and
# each direction's rows at that level only (alpha -> -1.0, the level kept as `level`).
for run in sys.argv[2:]:
    out = run.rstrip("/") + "_cal"
    os.makedirs(out, exist_ok=True)
    for name in sorted(n for n in os.listdir(run) if n.startswith("judged_")):
        rows = [json.loads(l) for l in open(os.path.join(run, name))]
        coh = defaultdict(list)
        for r in rows:
            coh[r["direction"], r["index"], r["alpha"]].append(r["coherent"] > 0.5)
        level = {}
        for (d, i, a), v in sorted(coh.items()):
            level.setdefault((d, i), a)
            if sum(v) / len(v) >= float(sys.argv[1]):
                level[d, i] = a
        keep = lambda r: r["alpha"] == level[r["direction"], r["index"]]
        cal = lambda r: {**r, "level": r["alpha"], "alpha": -1.0 if r["direction"] != "none" else 0.0}
        for prefix in ("raw_", "judged_", "rewarded_"):
            src = os.path.join(run, name.replace("judged_", "rewarded_" if prefix == "rewarded_" else "judged_"))
            if os.path.exists(src):
                with open(os.path.join(out, name.replace("judged_", prefix)), "w") as f:
                    f.writelines(json.dumps(cal(r)) + "\n" for r in map(json.loads, open(src)) if keep(r))
