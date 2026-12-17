"""Cache-size table (RQ5) from results/cache2_C*.mat (exp_cache2.m); prints rows
and writes them between the %<TAB:cache> markers of the paper."""
import re, numpy as np
from scipy.io import loadmat
from scipy import stats
PAPER = '../paper/tinyML Edge Caching.tex'
def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2: return (v.mean() if len(v) else np.nan), np.nan
    return v.mean(), stats.t.ppf(0.975, len(v) - 1)*v.std(ddof=1)/np.sqrt(len(v))
def pm(m, h): return '--' if np.isnan(m) else f"${m:+.2f}\\pm{h:.2f}$"
O = {c: loadmat(f'results/cache2_{c}.mat', squeeze_me=True, struct_as_record=False)['out'] for c in ('C1', 'C2', 'C3')}
fr = np.atleast_1d(O['C3'].fracs); rows = []
for b, f in enumerate(fr):
    cells = []
    for c in ('C1', 'C3'):                       # Class 2 is reported in the text
        H = O[c].H
        for k in (1, 2): cells.append(pm(*ci(100*(H[:, b, k] - H[:, b, 0]))))
    rows.append(f"{100*f:g}\\% & {O['C3'].H[:, b, 0].mean():.3f} & " + ' & '.join(cells) + r' \\')
tab = '\n'.join(rows); print(tab)
for b, f in enumerate(fr):
    H = O['C2'].H; print('C2', f, [pm(*ci(100*(H[:, b, k] - H[:, b, 0]))) for k in (1, 2)])
s = open(PAPER).read()
pat = re.compile(r'(%<TAB:cache>\n).*?(%</TAB:cache>)', re.S)
if pat.search(s): s = pat.sub(lambda m: m.group(1) + tab + '\n' + m.group(2), s); open(PAPER, 'w').write(s)
else: print('marker missing: cache')
