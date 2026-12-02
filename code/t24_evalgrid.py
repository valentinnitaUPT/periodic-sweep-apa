"""Sec. S5.2 of the Supplementary Material: effect of the evaluation grid on the sliding deconvolution, computed from the
true responses and the stored per-realization results (no new simulation of the estimators).
Table 2 evaluates all methods every N/64 = 512 samples, on a grid that contains the update instants of the
deconvolution (H = N/4 and N/16), so the held estimate is observed at lags 0, 512, ..., H-512 after its update.
The response is interpolated linearly between frames of L_f = 2048 samples whose nodes fall one sample after each
update; the drift variance after a lag l = m L_f + r is proportional to L_f m + r^2/L_f, and the difference between the
mean over all lags 0..H-1 and over the grid lags is 234.17 samples (EQLAG below). An evaluation at every sample adds
D_b = s^2 * (EQLAG/fs) * m_b to the misalignment of each band b, with s the temperature walk (deg C/sqrt(s)) and m_b
the band misalignment per deg C^2 between responses at T and T + dT; the cross term with the estimation error vanishes
to first order in the temperature increment. The adaptive estimates change at every sample and need no correction.
Outputs: per-band D (dB, for the 234.17-sample equivalent lag; add 12.05 dB for the mean over a hold interval of N/4
samples, as quoted in Secs. S5.2 and S6) and Table 2 / octave comparisons with the deconvolution corrected to uniform
evaluation, with the adaptive comparator of the same sweep.
History: v25 used an unfrozen-walk lag of 255.5 samples (approximate); v30 introduced the exact interpolated profile."""
import json, numpy as np
from scipy.stats import t as tdist
from realistic import images, synth, c_of, fs, N, LH
from rt4 import air, SCEN
OCT = ['31.5', '63', '125', '250', '500', '1000', '2000', '4000', '8000', '16000']
dist, amp = images()
def resp(T): c = c_of(T); return air(synth(dist, amp, c, LH, fs, 20), c)[:N]
f = np.abs(np.fft.fftfreq(N, 1 / fs)); band = {'full': f >= 0, 'inband': (f >= 20) & (f <= 20000), 'hf': f > 20000}
for o in OCT: fo = float(o); band[f'oct{o}'] = (f >= fo / np.sqrt(2)) & (f < fo * np.sqrt(2))
H0 = np.fft.fft(resp(20.0)); m = {}
for dT in [0.01, 0.002]:
    H1 = np.fft.fft(resp(20.0 + dT))
    m[dT] = {b: float(np.sum(np.abs(H1[i] - H0[i]) ** 2) / np.sum(np.abs(H0[i]) ** 2) / dT ** 2) for b, i in band.items()}
print('linearity (m at 0.01 / m at 0.002):', {b: round(m[0.01][b] / m[0.002][b], 3) for b in ['inband', 'oct63', 'oct8000']})
print('misalignment for 0.01 C, full band: %.1f dB' % (10 * np.log10(m[0.01]['full'] * 1e-4)))
# v30: exact lag profile under the linear interpolation of the response between frames of GSTEP = 2048 samples.
# The deconvolution updates at n = 2047 (mod 2048), one sample before an interpolation node, so the drift after an
# update consists of independent frame increments (to within one sample), with variance F*q + r^2/F for a lag
# l = qF + r (in units of the per-sample walk variance). The difference between the mean over all lags 0..H-1 and
# over the grid lags 0, 512, ..., H-512 is 234.17 samples for H = N/4 and N/16 (255.5 for an unfrozen walk).
F = 2048
def Dlag(l): q, r = divmod(l, F); return F * q + r * r / F
EQLAG = float(np.mean([Dlag(l) for l in range(8192)]) - np.mean([Dlag(l) for l in range(0, 8192, 512)]))
assert abs(EQLAG - (np.mean([Dlag(l) for l in range(2048)]) - np.mean([Dlag(l) for l in range(0, 2048, 512)]))) < 1e-9
print('equivalent lag (samples):', round(EQLAG, 2))
lag = EQLAG / fs; Dm = {sc: {b: SCEN[sc] ** 2 * lag * m[0.002][b] for b in band} for sc in SCEN}
for sc in SCEN: print(sc, 'D (dB):', {b: round(10 * np.log10(v), 1) for b, v in Dm[sc].items() if b in ('inband', 'oct63', 'oct1000', 'oct8000')})
A = json.load(open('rt8.json')); Dd = json.load(open('rt9.json')); TEST = range(2, 10); O1 = OCT[1:9]
def val(m_, sc, k, b, corr):
    src = A if m_ in A[f'{sc}_{k}'] else Dd; v = src[f'{sc}_{k}'][m_][b]
    return 10 * np.log10(10 ** (v / 10) + Dm[sc][b]) if (corr and 'slide' in m_) else v
def oavg(m_, sc, k, corr): return np.mean([val(m_, sc, k, f'oct{o}', corr) for o in O1])
def ci(d): d = np.array(d); return float(d.mean()), float(tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
out = {'D_dB': {sc: {b: float(10 * np.log10(v)) for b, v in Dm[sc].items()} for sc in SCEN}, 'cmp': {}}
for sc in SCEN:
    for dec in ['pink_slidex8192', 'pink_slidex2048', 'pink_slide1r8192', 'perfect_slidex8192', 'perfect_slidex2048', 'perfect_slide1r8192']:
        for corr in [False, True]:
            ad = 'pink_M4' if dec.startswith('pink') else 'perfect_M1'      # v30: adaptive comparator with the same sweep
            ib = ci([val(ad, sc, k, 'inband', corr) - val(dec, sc, k, 'inband', corr) for k in TEST])
            oc = ci([oavg(ad, sc, k, corr) - oavg(dec, sc, k, corr) for k in TEST])
            sh = float(np.mean([val(dec, sc, k, 'inband', True) - val(dec, sc, k, 'inband', False) for k in TEST]))
            out['cmp'][f'{sc}|{dec}|{"uniform" if corr else "grid"}'] = dict(adaptive=ad, inband_adaptive_minus_dec=ib, oct63_8k_adaptive_minus_dec=oc, inband_shift_dB=sh)
            print(f'{sc:4s} {dec:20s} {"uniform" if corr else "grid   "}: in-band {ad}-dec {ib[0]:+.2f}+-{ib[1]:.2f}  '
                  f'octaves {oc[0]:+.2f}+-{oc[1]:.2f}  (dec in-band shift {sh:+.3f} dB)')
json.dump(out, open('t24_evalgrid.json', 'w'), indent=1)
