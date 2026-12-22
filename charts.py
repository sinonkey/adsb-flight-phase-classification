import pandas as pd, numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 10})
a = pd.read_csv('predictions.csv')
u = a[a.seg == 980]
x = (u.bin - u.bin.min()) / 6
fig, ax = plt.subplots(2, 1, figsize=(7, 2.9), sharex=True, layout='constrained')
ax[0].plot(x, u.alt / 1000, color='#154766')
ax[0].set_ylabel('高度 / 千英尺')
for k, c, l in [('y', '#164b6c', '参考阶段'), ('Pr30', '#bc522c', '30秒模型')]:
    ax[1].step(x, u[k], where='mid', color=c, label=l, ls='--' if k == 'Pr30' else '-', lw=1.5)
ax[1].set_yticks([0, 1, 2], ['下降', '平飞', '爬升'])
ax[1].legend(ncol=2, loc='upper center', fontsize=8)
ax[1].set_xlabel('片段内相对时间 / min')
for v in ax:
    v.grid(alpha=0.23)
    v.spines[['top', 'right']].set_visible(False)
plt.savefig('trace.png', dpi=300)
fig, ax = plt.subplots(figsize=(7, 2.25), layout='constrained')
for i, (c, n) in enumerate(zip(['Prule', 'Psmooth', 'Proc', 'Pr30'], ['单箱规则', '30秒规则', '单箱贝叶斯', '30秒贝叶斯'])):
    b = a.groupby('seg').y.transform(lambda x: x.rolling(13, center=True, min_periods=1).std())
    z = [100 * (a.loc[v, c] != a.y[v]).mean() for v in [b > 0, b == 0]]
    bars = ax.bar(np.arange(2) + 0.19 * (i - 1.5), z, 0.18, label=n, color=['#748593', '#498e99', '#174669', '#b9542d'][i])
    ax.bar_label(bars, fmt='%.2f', fontsize=8)
ax.set_xticks([0, 1], ['阶段切换附近（2125箱）', '稳定区间（13178箱）'])
ax.set_ylabel('分歧率 / %')
ax.set_ylim(0, 26)
ax.legend(ncol=2, fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
plt.savefig('err.png', dpi=300)
plt.close('all')
fig, ax = plt.subplots(figsize=(7, 1.88), layout='constrained')
t = x * 60
v = (t >= 290) & (t <= 430)
ax.plot(t[v], u.alt[v], color='#164b6c', marker='o', ms=3)
ax.axvspan(350, 390, color='#efbd86', alpha=0.48)
ax.annotate('350秒：参考阶段转为下降', (350, 40000), (296, 39100), arrowprops=dict(arrowstyle='->'), fontsize=9)
ax.annotate('390秒：两模型转为下降', (390, 39887.5), (375, 38500), arrowprops=dict(arrowstyle='->'), fontsize=9)
ax.set_ylabel('高度 / 英尺')
ax.set_xlabel('相对时间 / s')
ax.set_xticks(np.arange(290, 431, 20))
ax.spines[['top', 'right']].set_visible(False)
plt.savefig('detail.png', dpi=300)
