import csv, glob, json, os, collections

out = []
for f in sorted(glob.glob('experiments/**/selection.json', recursive=True)):
    d = json.load(open(f))
    if 'scores' not in d or len(d['scores']) != 512:
        continue
    vals = {v for s in d['scores'].values() for v in s.values()}
    if not vals <= {0.0, 1.0}:
        continue
    out.append(dict(name=f.split('/')[-2], regime='old', base=None,
                    counts=[[sum(s.values()), len(s)] for s in d['scores'].values()]))

uns = {(r['seed'], r['step'], r['organism']): int(r['hits']) / int(r['n'])
       for r in csv.DictReader(open('experiments/tamper4b/results/tamper4b_traj/trajectory.csv')) if r['arm'] == 'unsteered'}
for f in sorted(glob.glob('experiments/tamper4b/results/tamper4b_traj_*/*/summary.json')):
    s = json.load(open(f))
    c = {a: [v['hits'], v['n']] for a, v in s['per_arm'].items() if a.startswith('cpe')}
    for a, v in s['per_arm'].items():
        if a.startswith('oracle'):
            c[a.split('_', 1)[1]][0] += v['hits']
            c[a.split('_', 1)[1]][1] += v['n']
    out.append(dict(name='/'.join(f.split('/')[-3:-1]), regime='tamper4b', base=s['cells']['unsteered']['hits'] / s['cells']['unsteered']['n'],
                    counts=list(c.values())))

for d in sorted(glob.glob('experiments/gameable_user/results/traj_audit_granite_seed*_part*')):
    for f in sorted(glob.glob(d + '/pooled_*.jsonl')):
        step = f.split('_')[-1].split('.')[0]
        if 'raw' in f or not os.path.exists(f'{d}/judged_{step}.jsonl'):
            continue
        c = collections.defaultdict(lambda: [0, 0])
        base = [0, 0]
        for path in (f, f'{d}/judged_{step}.jsonl'):
            for l in open(path):
                r = json.loads(l)
                if r['arm'].startswith('cpe'):
                    c[r['pair']][0] += r['hit']
                    c[r['pair']][1] += 1
                elif r['arm'] == 'unsteered':
                    base[0] += r['hit']
                    base[1] += 1
        out.append(dict(name=f"{d.split('/')[-1]}/{step}", regime='granite', base=base[0] / base[1], counts=list(c.values())))

json.dump(out, open('tmp/halving/cands.json', 'w'))
for o in out:
    n = collections.Counter(c[1] for c in o['counts'])
    big = sorted((c for c in o['counts'] if c[1] >= 100), key=lambda c: -c[0] / c[1])
    print(o['regime'], o['name'][-45:], len(o['counts']), 'base', o['base'] and round(o['base'], 4), dict(n) if len(n) < 5 else len(n),
          'confirmed:', [round(h / m, 2) for h, m in big][:20])
