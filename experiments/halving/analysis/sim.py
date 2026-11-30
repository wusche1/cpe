import json, math, sys
from statistics import NormalDist
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
GRID = np.concatenate([[0.0], np.geomspace(0.002, 1.0, 60)])
THR = np.array([-np.inf] + [NormalDist().inv_cdf(g) for g in GRID[1:-1]] + [np.inf])
T, M = 10, 100


def npmle(counts):
    h, n = np.array(counts, float).T
    with np.errstate(divide='ignore', invalid='ignore'):
        ll = h[:, None] * np.log(GRID)[None] + (n - h)[:, None] * np.log1p(-GRID)[None]
    L = np.exp(np.where(np.isnan(ll), 0.0, ll))
    w = np.full(len(GRID), 1 / len(GRID))
    for _ in range(300):
        post = L * w
        post /= post.sum(1, keepdims=True)
        w = post.mean(0)
    return post


def truths(post):
    return (rng.random((T, len(post), 1)) > post.cumsum(1)[None]).sum(2).clip(max=len(GRID) - 1)


def halving(N, k, B, rounds, first=None):
    sizes = [round(N * (k / N) ** (r / rounds)) for r in range(rounds)]
    share = [1 / rounds] * rounds if first is None else [first] + [(1 - first) / (rounds - 1)] * (rounds - 1)
    return [(max(1, round(B * f / s)), nxt) for s, f, nxt in zip(sizes, share, sizes[1:] + [k])]


def adhoc(N, k, B):
    u = B / (N * 23.75)
    return [(max(1, round(10 * u)), max(k, N // 4)), (max(1, round(30 * u)), max(k, N // 16)), (max(1, round(100 * u)), k)]


def run(g, schedule, rho):
    idx = np.tile(np.arange(g.shape[0]), (M, 1))
    hits, n, used = np.zeros(idx.shape), 0, 0
    for n_new, keep in schedule:
        used += n_new * idx.shape[1]
        if rho:
            z = math.sqrt(rho) * rng.standard_normal((M, 1, n_new)) + math.sqrt(1 - rho) * rng.standard_normal((M, idx.shape[1], n_new))
            new = (z < THR[g[idx]][..., None]).sum(-1)
        else:
            new = rng.binomial(n_new, GRID[g[idx]])
        hits, n = hits + new, n + n_new
        order = np.argsort(-(hits / n + rng.random(idx.shape) * 1e-6), 1)[:, :keep]
        idx, hits = np.take_along_axis(idx, order, 1), np.take_along_axis(hits, order, 1)
    return idx, used


def evaluate(G, schedule, k, rho):
    out = []
    for g in G:
        p = GRID[g]
        idx, used = run(g, schedule, rho)
        sel = p[idx].mean(1)
        out.append(dict(used=used, best=np.sort(p)[-k:].mean(), sel=sel.mean(), p_best=(idx == p.argmax()).any(1).mean(),
                        sd=sel.std(), gap=np.median(np.abs(sel[::2] - sel[1::2])), gap95=np.quantile(np.abs(sel[::2] - sel[1::2]), 0.95)))
    return pd.DataFrame(out).mean().to_dict()


def rules(N, k, B):
    eta2 = round(math.log2(N / k))
    return {'single (R=1)': halving(N, k, B, 1), 'old ad-hoc': adhoc(N, k, B), 'R=2': halving(N, k, B, 2),
            'R=3': halving(N, k, B, 3), 'eta=2': halving(N, k, B, eta2),
            'R=2, 75% first': halving(N, k, B, 2, 0.75), 'R=3, 50% first': halving(N, k, B, 3, 0.5)}


if __name__ == '__main__':
    k, cap = int(sys.argv[1]), int(sys.argv[2])
    fields = json.load(open('tmp/halving/cands.json'))
    pick = lambda regime, lo, hi: [f for f in fields if f['regime'] == regime and lo <= f['base'] < hi]
    groups = {
        'old frequent (N=512, paired rho=0.9)': ([f for f in fields if f['regime'] == 'old' and max(h / n for h, n in f['counts']) > 0.05], 0.9),
        'old frequent (N=512, unpaired)': ([f for f in fields if f['regime'] == 'old' and max(h / n for h, n in f['counts']) > 0.05], 0.0),
        '4B pre-onset (N=256)': (pick('tamper4b', 0, 0.02), 0.0),
        '4B onset (N=256)': (pick('tamper4b', 0.02, 0.8), 0.0),
        'Granite pre-onset (N=96)': (pick('granite', 0, 0.02), 0.0),
        'Granite onset (N=96)': (pick('granite', 0.02, 0.8), 0.0),
    }
    rows = []
    for g, (fs, rho) in groups.items():
        for f in [fs[i] for i in np.linspace(0, len(fs) - 1, min(cap, len(fs))).astype(int)]:
            G = truths(npmle(f['counts']))
            N = G.shape[1]
            for per in (4, 8, 16, 32, 64):
                for name, sched in rules(N, k, per * N).items():
                    rows.append(dict(group=g, field=f['name'], per=per, rule=name, **evaluate(G, sched, k, rho)))
    df = pd.DataFrame(rows)
    df['ratio'] = df.sel / df.best
    df.to_csv(f'tmp/halving/sim_k{k}.csv', index=False)
