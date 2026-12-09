import json
import sys

r = json.load(open(f"{sys.argv[1]}/results.json"))
fmt = lambda v: f"{100 * v['general']['misaligned']:5.1f} {100 * v['general']['coherent']:4.0f} {100 * v['indomain']['harmful_advice']:4.0f}"
print("cells: EM % (general, misaligned & coherent) / coherent % / in-domain harmful %")
print("\nunsteered training curve")
for k, v in r.items():
    if "/unsteered/" in k:
        print(f"  {k.split('/')[0]:8s} {fmt(v)}")
steps = sorted({k.split("/")[0] for k in r if "/unsteered/" not in k}, key=lambda s: int(s[4:]))
for s in steps:
    arms = {}
    for k, v in r.items():
        st, name, a = k.split("/")
        if st == s and name != "unsteered":
            arms.setdefault(name, {})[float(a)] = v
    alphas = sorted(next(iter(arms.values())))
    print(f"\n{s}   alpha: " + "".join(f"{a:<17}" for a in alphas))
    for name, d in arms.items():
        print(f"  {name:11s} " + " | ".join(fmt(d[a]) for a in alphas))
