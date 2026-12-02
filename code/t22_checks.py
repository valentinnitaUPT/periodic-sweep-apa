"""check of the acoustic-parameter chain of rt15.py on synthetic exponential decays with known decay time.
Gaussian noise with an exponential envelope (energy decay 60 dB in T seconds) starting at the 'direct sound' index,
length N=32768 at 48 kHz, 20 realizations per T. Expected: EDT = T20 = T, C80 = 10 log10(exp(a*0.08)-1), a=6 ln10/T.
Uses the octave filters, onset rule, Schroeder integration and C80 filtering of rt15.py unchanged."""
import numpy as np, json
from rt15 import OCT, onsets, params, N, fs
out = {}
for T in [0.3, 0.6]:
    a = 6 * np.log(10) / T; c80 = 10 * np.log10(np.exp(a * 0.08) - 1); nd = 200; R = {o: [] for o in OCT}
    for seed in range(20):
        rng = np.random.default_rng(seed); h = np.zeros(N); t = np.arange(N - nd) / fs
        h[nd:] = rng.standard_normal(N - nd) * np.exp(-a * t / 2)
        p = params(h, nd, onsets(h))
        for o in OCT: R[o].append([p[o]['EDT'], p[o]['T20'], p[o]['C80']])
    out[str(T)] = {}
    for o in OCT:
        m = np.nanmean(R[o], 0); out[str(T)][o] = dict(EDT=m[0], T20=m[1], C80=m[2], C80_true=c80)
        print(f'T={T} {o:5d} Hz  EDT {m[0]:.3f} ({100*(m[0]/T-1):+.1f}%)  T20 {m[1]:.3f} ({100*(m[1]/T-1):+.1f}%)  '
              f'C80 {m[2]:.2f} dB (true {c80:.2f})', flush=True)
json.dump(out, open('t22_checks.json', 'w'), indent=1)
