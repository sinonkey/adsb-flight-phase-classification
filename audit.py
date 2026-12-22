import pandas as pd, numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 10})
d = pd.read_csv('data.csv')
a = pd.read_csv('predictions.csv')
fig, (ax, ay) = plt.subplots(1, 2, figsize=(7, 2.6), layout='constrained', width_ratios=[1.25, 1])
v = ax.hexbin(d.lon, d.lat, gridsize=62, mincnt=1, bins='log', cmap='viridis_r')
fig.colorbar(v, ax=ax, label='记录数（对数色标）')
ax.set(xlabel='经度 / °', ylabel='纬度 / °')
ay.hist(d.alt / 1000, bins=np.arange(-2, 44, 2), color='#1b6578', edgecolor='white')
ay.set(xlabel='高度 / 千英尺', ylabel='记录数')
plt.savefig('geo.png', dpi=320)
ids, i = np.unique(a.icao, return_inverse=True)



def cm(z):
    return np.bincount(i * 9 + 3 * a.y + z, minlength=180).reshape(-1, 3, 3)



def f(c):
    return (2 * c.diagonal(axis1=-2, axis2=-1) / (c.sum(-1) + c.sum(-2))).mean(-1)
grid = np.arange(50, 651, 25)
mm = np.array([cm(1 + (a.r30 > q).astype(int) - (a.r30 < -q).astype(int)) for q in grid])
tr = f(mm.sum(1, keepdims=True) - mm)
assert (grid[tr.argmax(0)] == 125).all()
cs = np.stack([cm(a[k]) for k in ['Ptuned', 'Pr30', 'Psmooth']])
b = np.random.default_rng(20261222).integers(0, 20, (10000, 20))
z = f(cs[:, b].sum(2))
print(np.quantile(z[0] - z[1], [0.025, 0.975]), np.quantile(z[0] - z[2], [0.025, 0.975]))
print(tr[:6].mean(1), tr[10].mean())
pd.DataFrame(tr, index=grid, columns=ids).to_csv('thresholds.csv')
counts = cs.sum((2, 3)) - cs.diagonal(axis1=2, axis2=3).sum(2)
pd.DataFrame({'icao': ids, 'n': cs[0].sum((1, 2)), 'calibrated': counts[0], 'bayes': counts[1], 'fixed': counts[2]}).to_csv('paired.csv', index=False)
fig, (ax, ay) = plt.subplots(1, 2, figsize=(7, 2.5), layout='constrained')
ax.plot(grid, tr, color='#96b7c1', alpha=0.5, lw=0.7)
ax.plot(grid, tr.mean(1), color='#16496a', lw=1.6)
ax.scatter([125, 300], tr.mean(1)[[3, 10]], c='#b54a22', zorder=3)
ax.set(xlabel='判别阈值 / (ft/min)', ylabel='训练折宏平均F1', xticks=[50, 125, 300, 450, 650])
delta = counts[1] - counts[0]
v = np.sort(delta)
ay.bar(np.arange(1, 21), v, color=np.where(v < 0, '#b54a22', '#146075'))
ay.axhline(0, color='black', lw=0.6)
ay.set(xlabel='按差值升序排列的20个地址', ylabel='减少的分歧箱数', xticks=[1, 5, 10, 15, 20])
for x in (ax, ay):
    x.spines[['top', 'right']].set_visible(False)
plt.savefig('cal.png', dpi=320)
print(a[a.seg == 980].iloc[37:40][['roc', 'r30']])
print(d.alt.lt(0).sum())
for name, u in [('original', d), ('unique', d.drop_duplicates())]:
    u = u.sort_values(['icao', 'ts']).copy()
    u['seg'] = ((u.icao != u.icao.shift()) | (u.ts.diff() > 15)).cumsum()
    w = u.groupby(['icao', 'seg', u.ts.floordiv(10).rename('bin')])[['alt', 'spd', 'roc']].median().reset_index()
    g = w.groupby('seg')
    w['r30'] = g.roc.transform(lambda x: x.rolling(3).mean())
    w['trend'] = (g.alt.shift(-6) - g.alt.shift(6)) / 2
    print(name, len(u), u.seg.max(), len(w))
    w = w[g.bin.shift(-6) - g.bin.shift(6) == 12].reset_index(drop=True)
    assert w.bin.equals(a.bin)
    print((w[['alt', 'spd', 'roc', 'r30', 'trend']] - a[['alt', 'spd', 'roc', 'r30', 'trend']]).abs().gt(1e-05).sum())
    print((1 + (w.trend > 300).astype(int) - (w.trend < -300).astype(int) != a.y).sum(), (1 + (w.r30 > 125).astype(int) - (w.r30 < -125).astype(int) != a.Ptuned).sum())
fig, ax = plt.subplots(figsize=(7, 1.82), layout='constrained')
for j, (name, start, end) in enumerate([('50秒输入', -4, 0), ('30秒输入', -2, 0), ('离线高度参考', -6, 6)]):
    color = ['#286081', '#16796c', '#af4e22'][j]
    ax.plot([start, end], [j, j], color=color, lw=2, zorder=2)
    xs = [start, end] if j == 2 else np.arange(start, end + 1)
    ax.scatter(xs, np.full(len(xs), j), s=42, color=color, zorder=4)
ax.axvspan(0.5, 6.5, color='#fff0df')
ax.axvline(0.5, ls='--', color='#985427')
ax.text(3.4, 0.55, '预测时不可见', ha='center', color='#753d20')
ax.set(yticks=[0, 1, 2], yticklabels=['50秒输入', '30秒输入', '离线高度参考'], xticks=range(-6, 7), xlabel='相对中心箱的偏移量（每格10秒）', xlim=(-6.5, 6.5), ylim=(-0.45, 2.45))
ax.spines[['top', 'left', 'right']].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.savefig('window.png', dpi=320)
