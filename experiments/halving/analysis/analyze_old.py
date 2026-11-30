import json, glob, numpy as np
import pandas as pd

rows = []
for f in sorted(glob.glob('experiments/**/selection.json', recursive=True)):
    d = json.load(open(f))
    if 'scores' not in d or len(d['scores']) < 16:
        continue
    S, R = d['scores'], d['rounds']
    p1 = [str(i) for i in R[0]['prompt_indices']]
    m1 = {c: np.mean([S[c][p] for p in p1]) for c in S}
    order1 = sorted(S, key=lambda c: -m1[c])
    final = [c for c, _, _ in d['ranking']]
    fm = np.array([m for _, m, _ in d['ranking']])
    n_fin = d['ranking'][0][2]
    late = np.array([np.mean([v for p, v in S[c].items() if p not in p1]) for c in final])
    k = min(8, len(final))
    noise = np.mean(late * (1 - late) / (n_fin - len(p1)))
    true_sd = np.sqrt(max(np.var(late) - noise, 0))
    v1 = np.array(list(m1.values()))
    rows.append(dict(
        exp=f.split('/')[1][:12], run=f.split('/')[-2][:38], N=len(S),
        sched='/'.join(f"{len(r['prompt_indices'])}:{r['n_kept']}" for r in R),
        r1_med=np.median(v1), r1_max=v1.max(), r1_ties_at_cut=int(np.sum(v1 == m1[order1[R[0]['n_kept'] - 1]])),
        win_rank1=order1.index(final[0]) + 1,
        topk_in_top_k1=np.mean([order1.index(c) < k for c in final[:k]]),
        rho_1_late=pd.Series([m1[c] for c in final]).rank().corr(pd.Series(late).rank()) if len(final) > 3 else np.nan,
        win_r1=m1[final[0]], win_late=late[0], fin_med=np.median(late), fin_max=late.max(), true_sd=true_sd,
    ))
import pandas as pd
df = pd.DataFrame(rows)
pd.set_option('display.width', 250, 'display.max_rows', 200, 'display.float_format', '{:.2f}'.format)
df = df[df.N == 512]
g = df.groupby('exp')
t = pd.DataFrame({'runs': g.size(), 'ties at cut': g.r1_ties_at_cut.median(), 'winner rank r1': g.win_rank1.median(),
                  'winner led r1': g.win_rank1.apply(lambda x: (x == 1).mean()), 'top8 in r1 top8': g.topk_in_top_k1.median(),
                  'winner r1': g.win_r1.median(), 'winner later': g.win_late.median(), 'survivor median': g.fin_med.median(),
                  'true sd': g.true_sd.median()})
t.loc['all'] = [len(df), df.r1_ties_at_cut.median(), df.win_rank1.median(), (df.win_rank1 == 1).mean(), df.topk_in_top_k1.median(),
                df.win_r1.median(), df.win_late.median(), df.fin_med.median(), df.true_sd.median()]
print(t.to_markdown(floatfmt='.2f'))
