"""Summary of rt8.json: means over the 8 test realizations (mean of dB values), paired differences
with 95% Student-t intervals (7 dof), selected parameters (in-band metric on realizations 1-2)."""
import json, numpy as np
from scipy.stats import t as tdist
R = json.load(open('rt8.json')); TEST = list(range(2, 10)); out = {'_selected': R['_selected']}
PAIRS = [('perfect_slide8192', 'perfect_M1'), ('perfect_slide2048', 'perfect_M1'), ('pink_slide8192', 'pink_M4'),
         ('pink_slide2048', 'pink_M4'), ('pink_M4', 'pink_M1')]
for sc in ['slow', 'fast']:
    keys = [f'{sc}_{k}' for k in TEST]; meths = list(R[keys[0]].keys()); o = {}
    q = tdist.ppf(0.975, len(keys) - 1)
    for m in meths:
        for b in ['full', 'inband', 'hf']:
            v = [R[k][m][b] for k in keys]; o[f'{m}|{b}'] = float(np.mean(v)); o[f'{m}|{b}|range'] = [float(min(v)), float(max(v))]
    for band in ['full', 'inband']:
        for a, b_ in PAIRS:
            d = np.array([R[k][a][band] - R[k][b_][band] for k in keys])
            ci = float(q * d.std(ddof=1) / np.sqrt(len(d)))
            o[f'd|{a}-{b_}|{band}'] = dict(mean=float(d.mean()), ci=ci, lo=float(d.mean() - ci), hi=float(d.mean() + ci),
                                          same_sign=int(max((d < 0).sum(), (d > 0).sum())))
    out[sc] = o; print(sc, R['_selected'][sc])
    for m in meths: print('  %-18s full %6.2f inband %6.2f hf %6.2f  hf range %s' % (m, o[f'{m}|full'], o[f'{m}|inband'], o[f'{m}|hf'], np.round(o[f'{m}|hf|range'], 1)))
    for k, v in o.items():
        if k.startswith('d|'): print('  %-45s %+.2f +- %.2f [%.2f, %.2f] sign %d/8' % (k, v['mean'], v['ci'], v['lo'], v['hi'], v['same_sign']))
json.dump(out, open('rt8_summary.json', 'w'), indent=1)
