"""(merges into an existing t21_octave.json, so a run without --energy keeps the energy shares): octave-averaged comparison in the 48 kHz study, from the stored results only (no new simulation).
(1) Test realizations 3-10 (keys 2..9), parameters selected with the 20 Hz-20 kHz criterion: mean of the octave
    misalignments in dB, APA (M=4, exp. sweep) minus sliding deconvolution, paired 95% interval (Student t, 7 dof),
    octaves 63 Hz-8 kHz and 31.5 Hz-8 kHz, H = N/4 and N/16.
(2) Tuning realizations 1-2 (keys 0,1): parameters re-selected with the octave-averaged criterion (63 Hz-8 kHz, mean of
    dB values over octaves and realizations); selected values, grid edges and in-sample differences.
(3) Octave shares of the response energy within 20 Hz-20 kHz (true response, slow scenario, first evaluation instant)."""
import json, numpy as np, sys
from scipy.stats import t as tdist
A = json.load(open('rt8.json')); D = json.load(open('rt9.json'))
O1 = ['63', '125', '250', '500', '1000', '2000', '4000', '8000']; O0 = ['31.5'] + O1
TEST = range(2, 10); TUNE = [0, 1]
def oavg(e, octs): return np.mean([e[f'oct{o}'] for o in octs])
def test_val(m, sc, k, octs):
    src = A if m in A[f'{sc}_{k}'] else D; return oavg(src[f'{sc}_{k}'][m], octs)
out = json.load(open('t21_octave.json')) if __import__('os').path.exists('t21_octave.json') else {}  # merge (keeps energy_share)
for sc in ['slow', 'fast']:
    for dec in ['pink_slidex8192', 'pink_slidex2048', 'pink_slide1r8192']:
        for name, octs in [('63-8k', O1), ('31.5-8k', O0)]:
            d = np.array([test_val('pink_M4', sc, k, octs) - test_val(dec, sc, k, octs) for k in TEST])
            hw = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[f'test|{sc}|{dec}|{name}'] = [float(d.mean()), float(hw)]
            print(f'test {sc:4s} APA - {dec:18s} {name:8s}: {d.mean():+.2f} +- {hw:.2f} dB')
# (2) in-sample re-selection with the octave criterion
def tune(src, m, sc, octs=O1):
    cands = list(src[f'{sc}_{TUNE[0]}'][m].keys())
    val = {c: np.mean([oavg(src[f'{sc}_{k}'][m][c], octs) for k in TUNE]) for c in cands}
    ib = {c: 10 * np.log10(np.mean([10 ** (src[f'{sc}_{k}'][m][c]['inband'] / 10) for k in TUNE])) for c in cands}
    best = min(val, key=val.get); order = sorted(cands, key=float)
    return best, val[best], best in (order[0], order[-1]), val, ib
for sc in ['slow', 'fast']:
    res = {}
    for m, src in [('pink_M4', A), ('pink_M1', A), ('perfect_M1', A), ('pink_slidex8192', D), ('pink_slide1r8192', D), ('perfect_slidex8192', D)]:
        best, v, edge, val, ib = tune(src, m, sc); res[m] = (best, v, edge)
        print(f'tune {sc:4s} {m:18s} octave-criterion param {float(best):.3g} (edge {edge}) value {v:.2f} dB')
        out[f'tune|{sc}|{m}'] = dict(param=float(best), value=float(v), edge=bool(edge),
                                     inband_curve={c: float(x) for c, x in ib.items()}, octave_curve={c: float(x) for c, x in val.items()})
    for dec in ['pink_slidex8192', 'pink_slide1r8192']:
        print(f'tune {sc:4s} in-sample APA - {dec}: {res["pink_M4"][1] - res[dec][1]:+.2f} dB')
        out[f'tune|{sc}|diff|{dec}'] = float(res['pink_M4'][1] - res[dec][1])
if '--energy' in sys.argv:
    from rt11 import setup, sets, truth, fs
    Hg = setup('slow', 3, 24, 40.0); st, pe = sets(24); h = truth(pe[0], Hg)
    H = np.abs(np.fft.rfft(h)) ** 2; f = np.fft.rfftfreq(len(h), 1 / fs); band = (f >= 20) & (f <= 20000); E = H[band].sum()
    sh = {c: float(H[(f >= c / np.sqrt(2)) & (f < c * np.sqrt(2)) & band].sum() / E) for c in [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]}
    out['energy_share'] = sh; print('energy shares', {k: round(100 * v, 1) for k, v in sh.items()})
    print('8+16 kHz %.1f%%, >=2 kHz %.1f%%, <=250 Hz %.1f%%' % (100 * (sh[8000] + sh[16000]), 100 * sum(sh[c] for c in [2000, 4000, 8000, 16000]), 100 * sum(sh[c] for c in [31.5, 63, 125, 250])))
json.dump(out, open('t21_octave.json', 'w'), indent=1)
