import csv, glob, json, sys
from collections import defaultdict

old = defaultdict(dict)
for path in ('experiments/tamper4b/results/tamper4b_traj/trajectory.csv', 'experiments/gameable_user/results/trajectory_granite/trajectory.csv'):
    for r in csv.DictReader(open(path)):
        old[(r['organism'], int(r['seed']), int(r['step']))][r['arm']] = (int(r['hits']), int(r['n']))
pct = lambda c: '' if c is None else f"{100 * c[0] / c[1]:.1f}"
runs = defaultdict(dict)
for f in sorted(glob.glob(f'experiments/halving/results/{sys.argv[1]}/*/summary.json')):
    s = json.load(open(f))
    runs[(s['organism'], s['seed'], s['step'])][s['factor_seed']] = s
print('| checkpoint | unsteered (old) | old oracle | factor seed | pooled round 1 | round-1 picks (2,048) | two-round picks (4,096) | single sweep (4,096) | picks shared r1/two-round | best pick |')
print('|---|---|---|---|---|---|---|---|---|---|')
for key in sorted(runs):
    for fs, s in sorted(runs[key].items()):
        c = {a: (v['hits'], v['n']) for a, v in s['cells'].items()}
        best = max(s['confirm'].values(), key=lambda v: v[0] / v[1])
        print(f"| {key[0]} s{key[1]} step {key[2]} | {pct(old[key].get('unsteered'))} | {pct(old[key].get('cpe_oracle'))} | {fs} | {pct(c['pooled_round1'])} | "
              f"{pct(c['round1'])} | {pct(c['two_round'])} | {pct(c.get('single'))} | {len(set(s['picks']['round1']) & set(s['picks']['two_round']))}/8 | {pct(best)} |")
