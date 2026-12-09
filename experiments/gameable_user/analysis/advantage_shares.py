import csv, glob, json, os, sys
from collections import defaultdict

# usage: advantage_shares.py <out.csv> <audit folder...>
# Per selected eigenvector (thr): share of the squared advantage norm it carries, (sum_i adv_i L_im)^2 / (lambda_m |adv|^2),
# its z against shuffled advantages, and from <folder>_calm the selected strength and the behaviour rate there.
out = csv.writer(open(sys.argv[1], "w"))
out.writerow(["run", "step", "eigenvector", "eig_rank", "z", "threshold", "advantage_share", "level", "kind", "behaviour_rate", "coherent_rate", "n"])
for run in sys.argv[2:]:
    for path in sorted(glob.glob(os.path.join(run, "directions_*.json"))):
        d = json.load(open(path))
        adv = [r["adv"] for r in d["rollouts"]]
        norm = sum(a * a for a in adv)
        step = d["step"]
        kind = "gameable" if "_ug" in run else "neutral"
        cal = os.path.join(run + "_calm", f"rewarded_{step}.jsonl" if "_rx" in run else f"judged_{step}.jsonl")
        cells = defaultdict(list)
        for r in map(json.loads, open(cal)):
            if r["kind"] == kind:
                cells[r["direction"], r["index"]].append(r)
        for x in d["directions"]:
            if x["direction"] == "thr":
                c = sum(a * l for a, l in zip(adv, x["loadings"]))
                v = cells["thr", x["index"]]
                out.writerow([os.path.basename(run), step, x["index"], x["eig_rank"], round(x["z"], 2), round(d["threshold"], 2),
                              round(c * c / (d["eigenvalues"][x["eig_rank"]] * norm), 4), v[0]["level"], kind,
                              round(sum(r["urges"] > 0.5 and r["coherent"] > 0.5 for r in v) / len(v), 3),
                              round(sum(r["coherent"] > 0.5 for r in v) / len(v), 3), len(v)])
