""" independent check of the steady-state tracking MSD (Sec. 5.3) with a small filter, N=64, f_s=8 kHz,
exponential sweep: simulations started from w = h (c = 0, not from the model's stationary distribution),
run for 12000 periods, average over periods 3000-12000, 16 realizations, vs the exact model (Lyapunov)."""
import numpy as np, json
from theory2 import steady
from sweeps import apa_run, rw_output, pink_sweep
N = 64; fs = 8000; x = pink_sweep(N, fs); rng = np.random.default_rng(3)
h = rng.standard_normal(N) * np.exp(-np.arange(N) / 12); h /= np.linalg.norm(h)
SV2 = 1e-3; SQ2 = SV2 / N ** 2; DELTA = 1e-4 * N; P = 12000; ES = N; out = []
U2 = np.abs(np.fft.fft(x)) ** 2; print('spectral range %.1f dB' % (10 * np.log10(U2.max() / U2.min())))
for M in [1, 2, 4]:
    for mu in [1.0, 0.5, 0.2, 0.08]:
        th = steady(x, N, M, mu, DELTA, SV2, SQ2); vals = []
        for r in range(16):
            u = np.tile(x, P); d, Hb = rw_output(u, h, SQ2, ES, 7 + r)
            d = d + np.sqrt(SV2) * np.random.default_rng(70 + r).standard_normal(len(u))
            w, tr = apa_run(u, d, N, M, mu, DELTA, Hb[1].copy(), Hb, ES, 2 * N)
            vals.append(np.mean((tr * np.sum(Hb ** 2, 1))[P // 4:]))
        mc = float(np.mean(vals)); out.append(dict(M=M, mu=mu, mc=mc, exact=float(th)))
        print(M, mu, 'mc %.2f exact %.2f diff %+.2f dB' % (10 * np.log10(mc), 10 * np.log10(th), 10 * np.log10(mc / th)), flush=True)
json.dump(out, open('t17.json', 'w'), indent=1)
