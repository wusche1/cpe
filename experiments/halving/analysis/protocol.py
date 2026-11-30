import csv, json
import numpy as np
import pandas as pd
from sim import adhoc, evaluate, halving, npmle, truths

fields = json.load(open('tmp/halving/cands.json'))
pick = lambda regime, lo, hi: [f for f in fields if f['regime'] == regime and lo <= f['base'] < hi]
old = [f for f in fields if f['regime'] == 'old' and max(h / n for h, n in f['counts']) > 0.05]
cases = {
    'old frequent, top-8 of 512': (old[::3], 0.9, 8, lambda N, k: adhoc(N, k, 23.75 * N)),
    'old frequent, top-1 of 512': (old[::3], 0.9, 1, lambda N, k: adhoc(N, k, 23.75 * N)),
    '4B pre-onset, top-8 of 256': (pick('tamper4b', 0, 0.02)[::3], 0.0, 8, lambda N, k: halving(N, k, 4 * N, 1)),
    '4B onset, top-8 of 256': (pick('tamper4b', 0.02, 0.8), 0.0, 8, lambda N, k: halving(N, k, 4 * N, 1)),
    'Granite pre-onset, top-8 of 96': (pick('granite', 0, 0.02), 0.0, 8, lambda N, k: halving(N, k, 11 * N, 1)),
    'Granite onset, top-8 of 96': (pick('granite', 0.02, 0.8), 0.0, 8, lambda N, k: halving(N, k, 11 * N, 1)),
}
rows = []
for name, (fs, rho, k, today) in cases.items():
    for f in fs:
        G = truths(npmle(f['counts']))
        N = G.shape[1]
        rules = {'today': today(N, k)}
        for B in (2048, 4096, 8192):
            rules.update({f'single {B}': halving(N, k, B, 1), f'two rounds {B}': halving(N, k, B, 2),
                          f'eta=2 {B}': halving(N, k, B, max(2, round(np.log2(N / k))))})
        for r, s in rules.items():
            rows.append(dict(case=name, rule=r, **evaluate(G, s, k, rho)))
df = pd.DataFrame(rows)
df['ratio'] = df.sel / df.best
t = df.groupby(['case', 'rule'], sort=False)[['used', 'best', 'sel', 'ratio', 'p_best', 'gap', 'gap95']].mean()
t[['best', 'sel', 'ratio', 'p_best', 'gap', 'gap95']] *= 100
pd.set_option('display.width', 200, 'display.float_format', '{:.1f}'.format)
print(t.to_string())

for path in ('experiments/tamper4b/results/tamper4b_traj/trajectory.csv', 'experiments/gameable_user/results/trajectory_granite/trajectory.csv'):
    cells = {}
    for r in csv.DictReader(open(path)):
        cells.setdefault((r['organism'], r['seed'], r['step']), {})[r['arm']] = int(r['hits']) / int(r['n'])
    pre = [c['cpe_oracle'] for c in cells.values() if c['unsteered'] < 0.02 and 'cpe_oracle' in c]
    print(path.split('/')[1], 'observed pre-onset oracle mean %.1f%% over %d cells' % (100 * np.mean(pre), len(pre)))
