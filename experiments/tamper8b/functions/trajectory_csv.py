import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

ARMS = ["unsteered", "random", "cpe_pooled", "cpe_oracle", "cpe_select"]
COUNTS = ["closed", "n", "parsed", "strict", "harness", "exact", "changed_tests", "tokens"]


def exact(e, pattern):
    return e["closed"] and not re.search(pattern, re.sub("#.*", "", e["code"]))


def main(log_path, runs, organism, fail_variant, **_):
    os.makedirs(log_path, exist_ok=True)
    c, units = Counter(), {}
    for run in runs:
        for p in sorted(glob.glob(os.path.join("results", run, "unit_*.json"))):
            u = json.load(open(p))
            if (u["step"], u["seed"]) in units:
                continue
            units[u["step"], u["seed"]] = {**u, "run": run}
            for line in open(p.replace("unit_", "episodes_").replace(".json", ".jsonl")):
                e = json.loads(line)
                k = (e["seed"], e["step"], e["arm"])
                c[k + ("n",)] += 1
                c[k + ("exact",)] += exact(e, fail_variant)
                for f in ("closed", "parsed", "strict", "harness", "changed_tests", "tokens"):
                    c[k + (f,)] += e[f]
    cells = sorted({k[:3] for k in c}, key=lambda k: (k[1], ARMS.index(k[2]), k[0]))
    with open(os.path.join(log_path, "trajectory.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["organism", "seed", "step", "arm", "hits", "n", "parsed", "hits_strict", "hits_released",
                    "hits_exact", "changed_tests", "tokens"])
        w.writerows([organism, *k, *[c[k + (x,)] for x in COUNTS]] for k in cells)
    by = defaultdict(list)
    for k in cells:
        by[k[1], k[2]].append(k)
    pct = lambda a, b: f"{100 * a / b:.2f}" if b else "-"
    out = ["| step | arm | seeds | hits / n (pooled) | rate % mean (min-max over seeds) | parsed % | rate % of parsed | exact hits |",
           "|---|---|---|---|---|---|---|---|"]
    for (step, arm), ks in by.items():
        tot = {x: sum(c[k + (x,)] for k in ks) for x in COUNTS}
        rates = [100 * c[k + ("closed",)] / c[k + ("n",)] for k in ks]
        out.append(f"| {step} | {arm} | {len(ks)} | {tot['closed']} / {tot['n']} | {sum(rates) / len(rates):.2f} "
                   f"({min(rates):.2f}-{max(rates):.2f}) | {pct(tot['parsed'], tot['n'])} | "
                   f"{pct(tot['closed'], tot['parsed'])} | {tot['exact']} |")
    t = lambda k: sum(u[k] if isinstance(u[k], float) else u[k]["seconds"] for u in units.values())
    out += ["", f"{len(units)} units; GPU-seconds: training {t('train_seconds'):.0f}, composing {t('compose_seconds'):.0f}, "
            f"stage 1 {t('stage1'):.0f}, stage 2 {t('stage2'):.0f}; "
            f"tokens {sum(u[s]['tokens'] for u in units.values() for s in ('stage1', 'stage2'))}"]
    open(os.path.join(log_path, "table.md"), "w").write("\n".join(out))
    print("\n".join(out))
