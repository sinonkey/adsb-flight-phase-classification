from pathlib import Path
import numpy as np, pandas as pd, urllib.request, hashlib
url = 'https://raw.githubusercontent.com/junzis/flight-data-processor/master/data/sample_adsb_decoded.csv'
if not Path('data.csv').exists():
    urllib.request.urlretrieve(url, 'data.csv')
if hashlib.sha256(Path('data.csv').read_bytes()).hexdigest() != 'e2fbbfde80a5cd310e0849eb77b0f3563f6f75f2f827116705c9aeaf2530ce39':
    raise ValueError('Unexpected data.csv. Check the upstream sample before continuing.')
d = pd.read_csv('data.csv').sort_values(['icao', 'ts'])
d['seg'] = ((d.icao != d.icao.shift()) | (d.ts.diff() > 15)).cumsum()
a = d.groupby(['icao', 'seg', d.ts.floordiv(10).rename('bin')])[['alt', 'spd', 'roc']].median().reset_index()
g = a.groupby('seg')
a['trend'] = (g.alt.shift(-6) - g.alt.shift(6)) / 2
a['r50'] = g.roc.transform(lambda v: v.rolling(5).mean())
a['r30'] = g.roc.transform(lambda v: v.rolling(3).mean())
a = a[g.bin.shift(-6) - g.bin.shift(6) == 12].copy()
print(len(d), len(a), a.icao.nunique(), a.seg.nunique(), d.ts.min())



def label(x, h=300):
    return (x > h).astype(int) - (x < -h).astype(int) + 1



def score(y, z):
    c = np.bincount(3 * y + z, minlength=9).reshape(3, 3)
    return np.array([(y == z).mean(), np.mean(2 * c.diagonal() / (c.sum(0) + c.sum(1))), *c.diagonal() / c.sum(1)])



def fit(y, cols):
    X = a[cols].to_numpy()
    z = np.zeros(len(y), int)
    for v in sorted(a.icao.unique()):
        test = (a.icao == v).to_numpy()
        s = []
        for k in range(3):
            x = X[~test & (y == k)]
            var = x.var(0) + 1e-06
            s.append(np.log(len(x)) - 0.5 * (np.log(var) + (X[test] - x.mean(0)) ** 2 / var).sum(1))
        z[test] = np.argmax(s, 0)
    return z
a['fold'] = a.icao
for h in (300, 200, 400):
    y = label(a.trend.values, h)
    print(h, np.bincount(y))
    for col in ['rule', 'smooth', 'alt spd', 'roc', 'r30', 'r50', 'alt spd r50']:
        z = label(a.roc.values, h) if col == 'rule' else label(a.r30.values, h) if col == 'smooth' else fit(y, col.split())
        print(col, score(y, z).round(4) if h == 300 else round(score(y, z)[1], 4))
        if h == 300:
            a['P' + col] = z
    if h == 300:
        a['y'] = y
y = a.y.values
for col in ['rule', 'smooth', 'roc', 'r30', 'r50', 'alt spd r50']:
    z = a['P' + col].values
    print(col, np.bincount(3 * y + z, minlength=9), sum((a.seg.diff() == 0) & (a.bin.diff() == 1) & (a['P' + col].diff() != 0)))
print('ref', sum((a.seg.diff() == 0) & (a.bin.diff() == 1) & (a.y.diff() != 0)))
for col in ['Proc', 'Pr30', 'rule']:
    e = a['Prule' if col == 'rule' else col] != a.y
    print(col, e.sum(), e.groupby(a.icao).sum().values)
print('wins', ((a.Pr30 == a.y).groupby(a.icao).sum() - (a.Proc == a.y).groupby(a.icao).sum()).values)
print(pd.to_datetime(d.ts.min(), unit='s'))
b = a.groupby('seg').y.transform(lambda x: x.rolling(13, center=True, min_periods=1).std())
for v in [b > 0, b == 0, b.isna()]:
    print(v.sum(), [(a.loc[v, c] != a.y[v]).sum() for c in ['Prule', 'Psmooth', 'Proc', 'Pr30']])
print(a.groupby('seg').alt.agg(['size', 'min', 'max']).nlargest(5, 'size'))



def tuned(v, y):
    """Select a threshold on training aircraft only, then predict the held-out group."""
    grid = np.arange(50, 651, 25)
    ids, ix = np.unique(a.icao, return_inverse=True)
    counts = np.stack([np.bincount(9 * ix + 3 * y + label(v, q), minlength=9 * len(ids)).reshape(-1, 3, 3) for q in grid])
    train = counts.sum(1, keepdims=True) - counts
    f = (2 * train.diagonal(axis1=2, axis2=3) / (train.sum(2) + train.sum(3))).mean(2)
    q = grid[f.argmax(0)]
    return (q[ix], label(v, q[ix]))
for h in [200, 300, 400]:
    y = label(a.trend.values, h)
    q, z = tuned(a.r30.values, y)
    print('threshold', h, np.unique(q, return_counts=True), score(y, z), sum(y != z))
    if h == 300:
        a['cut'] = q
        a['Ptuned'] = z
        print(np.bincount(3 * y + z, minlength=9))
        for col in ['Pr30', 'Ptuned']:
            print(col, [(a.loc[v, col] != a.y[v]).sum() for v in [b > 0, b == 0, b.isna()]])
        print('paired', ((a.Pr30 == a.y).groupby(a.icao).sum() - (a.Ptuned == a.y).groupby(a.icao).sum()).values)
u = a[a.seg == 980].copy()
u['sec'] = (u.bin - u.bin.min()) * 10
print(u.loc[u.sec.between(290, 430), ['sec', 'alt', 'r30', 'trend', 'y', 'Pr30', 'Ptuned']].to_string(index=False))
a.to_csv('predictions.csv', index=False)
metrics = {name: score(a.y.values, a[name].values) for name in a.columns if name.startswith('P')}
pd.DataFrame.from_dict(metrics, orient='index', columns=['accuracy', 'macro_f1', 'recall_descent', 'recall_level', 'recall_climb']).to_csv('metrics.csv')
# Compare reference intervals on identical eligible bins.
a['past'] = (a.alt - g.alt.shift(12).reindex(a.index)) / 2
a['future'] = (g.alt.shift(-12).reindex(a.index) - a.alt) / 2
a = a[g.bin.shift(-12).reindex(a.index) - g.bin.shift(12).reindex(a.index) == 24].copy()
for name in ['past', 'trend', 'future']:
    y = label(a[name].values)
    q, z = tuned(a.r30.values, y)
    print(name, len(a), [round(score(y, v)[1], 5) for v in [a.Psmooth.values, z, fit(y, ['r30']), fit(y, ['r50'])]], np.unique(q))
