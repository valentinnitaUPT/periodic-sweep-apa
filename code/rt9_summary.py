"""Summary of rt9.json (deconvolution with exact-model per-bin forgetting 'slidex', single forgetting 'slide1r')
combined with the adaptive results of rt8.json on the same 8 test realizations."""
import json, numpy as np
from scipy.stats import t as tdist
R8 = json.load(open('rt8.json')); R9 = json.load(open('rt9.json')); TEST = list(range(2, 10)); q = tdist.ppf(0.975, 7)
OCT = ['oct31.5', 'oct63', 'oct125', 'oct250', 'oct500', 'oct1000', 'oct2000', 'oct4000', 'oct8000', 'oct16000']
def val(sc, k, m, b):
    src = R9 if 'slidex' in m or 'slide1r' in m else R8
    return src[f'{sc}_{k}'][m][b]
out = {'_selected': R9['_selected']}
PAIRS = [('perfect_slidex8192', 'perfect_M1'), ('perfect_slidex2048', 'perfect_M1'), ('pink_slidex8192', 'pink_M4'), ('pink_slidex2048', 'pink_M4'),
         ('perfect_slide1r8192', 'perfect_slidex8192'), ('pink_slide1r8192', 'pink_slidex8192'), ('perfect_slide1r2048', 'perfect_slidex2048'), ('pink_slide1r2048', 'pink_slidex2048'),
         ('perfect_slide1r8192', 'perfect_M1'), ('pink_slide1r8192', 'pink_M4'), ('pink_slidex8192', 'pink_slide8192')]
METH = ['perfect_M1', 'perfect_slidex8192', 'perfect_slidex2048', 'perfect_slide1r8192', 'perfect_slide1r2048', 'pink_M1', 'pink_M4', 'pink_slidex8192', 'pink_slidex2048', 'pink_slide1r8192', 'pink_slide1r2048']
for sc in ['slow', 'fast']:
    o = {}
    for m in METH:
        for b in ['full', 'inband', 'hf'] + OCT:
            v = [val(sc, k, m, b) for k in TEST]; o[f'{m}|{b}'] = float(np.mean(v)); o[f'{m}|{b}|range'] = [float(min(v)), float(max(v))]
    for a, b_ in PAIRS:
        for band in ['full', 'inband', 'hf'] + OCT:
            d = np.array([val(sc, k, a, band) - val(sc, k, b_, band) for k in TEST]); ci = float(q * d.std(ddof=1) / np.sqrt(8))
            o[f'd|{a}-{b_}|{band}'] = dict(mean=float(d.mean()), ci=ci, same_sign=int(max((d < 0).sum(), (d > 0).sum())))
    out[sc] = o; print(sc, R9['_selected'][sc]['param'])
    for m in METH: print('  %-22s full %6.2f inband %6.2f hf %6.2f' % (m, o[f'{m}|full'], o[f'{m}|inband'], o[f'{m}|hf']))
    for a, b_ in PAIRS:
        print('  %-42s' % (a + '-' + b_), ' '.join('%s %+.2f±%.2f' % (bd, o[f'd|{a}-{b_}|{bd}']['mean'], o[f'd|{a}-{b_}|{bd}']['ci']) for bd in ['full', 'inband']),
              '| oct', ' '.join('%+.1f' % o[f'd|{a}-{b_}|{bd}']['mean'] for bd in OCT))
json.dump(out, open('rt9_summary.json', 'w'), indent=1)
