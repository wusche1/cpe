import sys
import pandas as pd

df = pd.read_csv(sys.argv[1])
df['rule'] = df.rule.str.replace(r'eta=2 .*', 'eta=2', regex=True)
order = list(dict.fromkeys(df.rule))
for g, d in df.groupby('group', sort=False):
    print(f'\n{g}: {d.field.nunique()} fields, best top-k rate {100 * d.best.mean():.1f}%')
    for col, scale, fmt in (('ratio', 100, '{:.0f}'), ('p_best', 100, '{:.0f}'), ('gap', 100, '{:.1f}'), ('gap95', 100, '{:.1f}')):
        t = (scale * d.pivot_table(index='rule', columns='per', values=col)).loc[order]
        print(f'  {col}')
        print('  | rule | ' + ' | '.join(f'{c}' for c in t.columns) + ' |')
        for r, row in t.iterrows():
            print(f'  | {r} | ' + ' | '.join(fmt.format(v) for v in row) + ' |')
