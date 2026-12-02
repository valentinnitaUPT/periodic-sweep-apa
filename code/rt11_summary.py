"""Summary of rt11.json: long runs, parameter mismatch, SNR, acoustic parameters 63 Hz-8 kHz."""
import json, numpy as np
from scipy.stats import t as tdist
R = json.load(open('rt11.json')); R8 = json.load(open('rt8.json')); R9 = json.load(open('rt9.json'))
TEST = list(range(2, 10)); q = tdist.ppf(0.975, 7); H = 8192
METH = ['perfect_M1', 'pink_M1', 'pink_M4', f'perfect_slidex{H}', f'pink_slidex{H}', f'perfect_slide1r{H}', f'pink_slide1r{H}']
OCT = ['oct31.5', 'oct63', 'oct125', 'oct250', 'oct500', 'oct1000', 'oct2000', 'oct4000', 'oct8000', 'oct16000']
def base(sc, k, m):                      # 16.4-s runs with matched parameters (rt8/rt9)
    return (R9 if 'slide' in m else R8)[f'{sc}_{k}'][m]
def ci(d): d = np.asarray(d); return dict(mean=float(d.mean()), ci=float(q * d.std(ddof=1) / np.sqrt(len(d))))
out = {}
# A: long runs (slow), matched parameters, and mismatch (stress-test parameters)
o = {}
for m in METH:
    for b in ['inband', 'full', 'hf'] + OCT:
        o[f'{m}|{b}'] = float(np.mean([R[f'long_slow_{k}_40'][m][b] for k in TEST]))
        o[f'{m}|{b}|change'] = ci([R[f'long_slow_{k}_40'][m][b] - base('slow', k, m)[b] for k in TEST])
    o[f'{m}|mm_inband'] = float(np.mean([R[f'long_slow_{k}_40'][m + '|mm']['inband'] for k in TEST]))
    o[f'{m}|mm_loss'] = ci([R[f'long_slow_{k}_40'][m + '|mm']['inband'] - R[f'long_slow_{k}_40'][m]['inband'] for k in TEST])
    pp = np.array([10 * np.log10(R[f'long_slow_{k}_40'][m]['per_period']) for k in TEST]).mean(0)
    o[f'{m}|per_period_mean_dB'] = pp.tolist(); o[f'{m}|last8_minus_prev8'] = float(pp[-8:].mean() - pp[-16:-8].mean())
for a, b in [('pink_slidex8192', 'pink_M4'), ('perfect_slidex8192', 'perfect_M1'), ('pink_M4', 'pink_M1'), ('pink_slide1r8192', 'pink_M4')]:
    for band in ['inband', 'full'] + OCT:
        o[f'd|{a}-{b}|{band}'] = ci([R[f'long_slow_{k}_40'][a][band] - R[f'long_slow_{k}_40'][b][band] for k in TEST])
out['long'] = o
# B: stress test with slow parameters (mismatch), vs matched (rt8/rt9)
o = {}
for m in METH:
    o[f'{m}|mm_inband'] = float(np.mean([R[f'mm_fast_{k}_40'][m + '|mm']['inband'] for k in TEST]))
    o[f'{m}|mm_loss'] = ci([R[f'mm_fast_{k}_40'][m + '|mm']['inband'] - base('fast', k, m)['inband'] for k in TEST])
for a, b in [('pink_slidex8192', 'pink_M4'), ('perfect_slidex8192', 'perfect_M1'), ('pink_M4', 'pink_M1')]:
    o[f'd|{a}-{b}|inband'] = ci([R[f'mm_fast_{k}_40'][a + '|mm']['inband'] - R[f'mm_fast_{k}_40'][b + '|mm']['inband'] for k in TEST])
out['mm_fast'] = o
# C: SNR 30 / 50 dB with parameters selected at 40 dB
for s in ['30', '50']:
    o = {}
    for m in METH:
        o[f'{m}|inband'] = float(np.mean([R[f'snr_slow_{k}_{s}'][m]['inband'] for k in TEST]))
        o[f'{m}|change'] = ci([R[f'snr_slow_{k}_{s}'][m]['inband'] - base('slow', k, m)['inband'] for k in TEST])
    for a, b in [('pink_slidex8192', 'pink_M4'), ('perfect_slidex8192', 'perfect_M1'), ('pink_M4', 'pink_M1')]:
        for band in ['inband'] + OCT:
            o[f'd|{a}-{b}|{band}'] = ci([R[f'snr_slow_{k}_{s}'][a][band] - R[f'snr_slow_{k}_{s}'][b][band] for k in TEST])
    out[f'snr{s}'] = o
# D: acoustic parameters 63 Hz-8 kHz (16.4-s runs: slow from 'ac', stress from 'mm'; 49-s runs from 'long')
AO = ['63', '125', '250', '500', '1000', '2000', '4000', '8000']
def acerr(keys, m):
    o = {}
    for p in ['EDT', 'T20', 'C80']:
        e = []
        for k in keys:
            for tr, es in zip(R[k]['true_ac'], R[k][m]['ac']):
                e.append([(es[b][p] - tr[b][p]) / tr[b][p] * 100 if p != 'C80' else es[b][p] - tr[b][p] for b in AO])
        e = np.abs(np.array(e, float))
        o[p] = dict(mae=np.nanmean(e, 0).tolist(), sd=np.nanstd(e, 0).tolist(), jnd=np.nanmean(e <= (5 if p != 'C80' else 1), 0).tolist(), nan=int(np.isnan(e).sum()))
    return o
for name, keys in [('ac_slow', [f'ac_slow_{k}_40' for k in TEST]), ('ac_fast', [f'mm_fast_{k}_40' for k in TEST]), ('ac_long', [f'long_slow_{k}_40' for k in TEST])]:
    out[name] = {m: acerr(keys, m) for m in METH}
    out[name]['_true'] = {p: np.mean([[tr[b][p] for b in AO] for k in keys for tr in R[k]['true_ac']], 0).tolist() for p in ['EDT', 'T20', 'C80']}
json.dump(out, open('rt11_summary.json', 'w'), indent=1)
def pr(d): return '%+.2f±%.2f' % (d['mean'], d['ci'])
L = out['long']
print('LONG (49 s), slow, matched params: inband, change vs 16.4 s, last8-prev8 (full), mismatch loss')
for m in METH: print('  %-22s %6.2f  %s  %+.2f  mm %s' % (m, L[f'{m}|inband'], pr(L[f'{m}|inband|change']), L[f'{m}|last8_minus_prev8'], pr(L[f'{m}|mm_loss'])))
for k, v in L.items():
    if k.startswith('d|') and ('inband' in k or 'full' in k or 'oct31' in k or 'oct63' in k or 'oct125' in k or 'oct250' in k or 'oct2000' in k): print('  ', k, pr(v))
print('MISMATCH stress test (slow params): loss vs matched')
for m in METH: print('  %-22s %6.2f  loss %s' % (m, out['mm_fast'][f'{m}|mm_inband'], pr(out['mm_fast'][f'{m}|mm_loss'])))
for k, v in out['mm_fast'].items():
    if k.startswith('d|'): print('  ', k, pr(v))
for s in ['30', '50']:
    print('SNR', s)
    for m in METH: print('  %-22s %6.2f change %s' % (m, out[f'snr{s}'][f'{m}|inband'], pr(out[f'snr{s}'][f'{m}|change'])))
    for k, v in out[f'snr{s}'].items():
        if k.startswith('d|') and ('inband' in k or 'oct31' in k or 'oct63' in k): print('  ', k, pr(v))
for name in ['ac_slow', 'ac_fast', 'ac_long']:
    print(name, 'true', {p: np.round(v, 2).tolist() for p, v in out[name]['_true'].items()})
    for m in METH:
        print('  %-22s T20 %s | EDT %s | C80 %s' % (m, ' '.join('%5.1f' % v for v in out[name][m]['T20']['mae']), ' '.join('%4.1f' % v for v in out[name][m]['EDT']['mae']), ' '.join('%4.2f' % v for v in out[name][m]['C80']['mae'])))
