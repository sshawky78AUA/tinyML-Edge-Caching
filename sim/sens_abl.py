"""Energy sensitivity and ablation tables for the revised paper.

Run from sim/ after aggregate2.m ('' and 'mt'). The node energy of a run is
E_EN = e_cpu*C_cpu + e_npu*C_npu + E_wk*N_wk + T*P_slp, and the sleep term is
the same for every configuration of a class, so the change of E_EN under any
profile follows exactly from the recorded changes of C_cpu, C_npu and N_wk.
The gain is G = -(dE_EN + e_b*dB), and the break-even backhaul energy is
e_b* = dE_EN/(-dB). Tables go between the %<TAB:sens> and %<TAB:ablation>
markers of the paper; a summary goes to results/sens_abl.json.
"""
import json, re, numpy as np
from scipy import stats

PAPER = '../paper/tinyML Edge Caching.tex'
EB = 1e-6                       # nominal backhaul energy (J/byte)
A = json.load(open('results/results2.json'))
try:
    AM = json.load(open('results/results2mt.json'))
except FileNotFoundError:
    AM = None
CL = ['C1', 'C2', 'C3', 'C4']


def ci(v):
    v = np.asarray([x for x in v if x is not None and not np.isnan(x)], float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def pm(m, h, d=1):
    if np.isnan(m):
        return '--'
    return f"${m:+.{d}f}$" if (np.isnan(h) or h < 0.5*10**-d) else f"${m:+.{d}f}\\pm{h:.{d}f}$"


def seeds(D, c):
    s = D[c]['seeds']
    return s if isinstance(s, list) else [s]


def scen(c, en):
    """Profile variations per class: (label, range, ecpu, enpu, Ewk)."""
    e, n, w = en['ecpu'], en['enpu'], en['Ewk']
    if c in ('C1', 'C2'):
        return [('Nominal', '', e, n, w),
                ('$e^\\rmsub{cpu}_p$', '$\\times0.8$', 0.8*e, n, w),
                ('$e^\\rmsub{cpu}_p$', '$\\times1.2$', 1.2*e, n, w),
                ('$E^\\rmsub{wk}_p$', '$\\times2$', e, n, 2*w),
                ('Both', '$\\times1.2$, $\\times2$', 1.2*e, n, 2*w)]
    if c == 'C3':
        return [('Nominal', '', e, n, w),
                ('$e^\\rmsub{npu}_p$', '$\\times0.5$', e, 0.5*n, w),
                ('$e^\\rmsub{npu}_p$', '$\\times4$', e, 4*n, w),
                ('CPU energy', '$\\times2$', 2*e, n, w),
                ('Both', '$\\times4$, $\\times2$', 2*e, 4*n, w)]
    pact = e*en['phi']                                  # Class 4: active power
    return [('Nominal', '', e, n, w),
            ('$e^\\rmsub{cpu}_p=e^\\rmsub{npu}_p$', '$\\times0.5$', 0.5*e, 0.5*n, w),
            ('$e^\\rmsub{cpu}_p=e^\\rmsub{npu}_p$', '$\\times1.5$', 1.5*e, 1.5*n, w),
            ('$\\tau^\\rmsub{wk}_p$', '100~$\\mu$s', e, n, pact*100e-6),
            ('Both', '$\\times1.5$, 100~$\\mu$s', 1.5*e, 1.5*n, 1.5*pact*100e-6)]


def dE(x, ec, en_, ew):
    return ec*x['dCcpu'] + en_*x['dCnpu'] + ew*x['dNwk']


summary, rows = {}, []
for i, c in enumerate(CL):
    en = A[c]['energy']; ss = seeds(A, c)
    sel = [s['single'][s['best'][1]] for s in ss if s['best'][1] != 'b' and 'dCcpu' in s['single'][s['best'][1]]]
    cmb = [s['comb_res'] for s in ss if 'dCcpu' in s['comb_res']]
    summary[c] = []
    first = True
    for lab, rng, ec, n_, w in [scen(c, en)[q] for q in (0, 1, 4)]:   # nominal, lower bound, combined worst case
        g2 = [-(dE(x, ec, n_, w) + EB*x['dB']) for x in sel]
        gs = [-(dE(x, ec, n_, w) + EB*x['dB']) for x in cmb]
        eb = [dE(x, ec, n_, w)/(-x['dB']) for x in sel if x['dB'] < 0]
        m2, m3, mb = ci(g2), ci(gs), ci(eb)
        summary[c].append(dict(label=lab, range=rng, G2=m2, Gstar=m3, ebstar=mb,
                               nneg2=int(sum(g < 0 for g in g2)), n=len(g2)))
        cls = str(i+1) if first else ''
        first = False
        rows.append(f"{cls} & {lab} & {rng} & {pm(*m2)} & {pm(*m3)} & ${mb[0]*1e9:.3g}$ \\\\")
    if i < 3:
        rows.append('\\midrule')
sens = '\n'.join(rows)

# ---- ablations ----
AB = [('adm', 'S2 as admission filter, ARC evicts'), ('full', 'S2 admits and evicts'),
      ('mk_base', 'Markov prefetch behind ARC'), ('mk_s2', 'Markov prefetch behind S2'),
      ('s3_s2', 'S3 model behind S2')]


def abl(D, c):
    runs = D[c].get('abl')
    if runs is None:
        return None
    runs = runs if isinstance(runs, list) else [runs]
    res = {}
    for k, _ in AB:
        v = [(r[k]['H'] - r['base']['H'])*100 for r in runs if k in r and 'base' in r]
        g = [r['base']['Esys'] - r[k]['Esys'] for r in runs if k in r and 'base' in r]
        res[k] = (ci(v), ci(g))
    return res


cols = [(A, c) for c in CL] + ([(AM, 'C1'), (AM, 'C3')] if AM else [])
T = [abl(D, c) for D, c in cols]
rows = []
for k, lab in AB:
    for q, unit, d in ((0, '$\\Delta H$', 2), (1, '$G$', 1)):
        cells = ['--' if t is None or np.isnan(t[k][q][0]) else pm(*t[k][q], d=d) for t in T]
        rows.append(f"{lab if q == 0 else ''} & {unit} & " + ' & '.join(cells) + ' \\\\')
abltab = '\n'.join(rows)
summary['ablation'] = {f"{'mt_' if j >= 4 else ''}{cols[j][1]}": T[j] for j in range(len(cols))}

s = open(PAPER).read()
for k, v in (('sens', sens), ('ablation', abltab)):
    pat = re.compile(r'(%<TAB:' + k + r'>\n).*?(%</TAB:' + k + r'>)', re.S)
    if pat.search(s):
        s = pat.sub(lambda m: m.group(1) + v + '\n' + m.group(2), s)
    else:
        print('marker missing:', k)
open(PAPER, 'w').write(s)
json.dump(summary, open('results/sens_abl.json', 'w'), indent=1, default=float)
for c in CL:
    for r in summary[c]:
        print(c, r['label'], r['range'], 'G2 %.2f±%.2f' % r['G2'], 'G* %.2f±%.2f' % r['Gstar'],
              'eb* %.3g nJ/B' % (r['ebstar'][0]*1e9), f"neg {r['nneg2']}/{r['n']}")
print(abltab)
