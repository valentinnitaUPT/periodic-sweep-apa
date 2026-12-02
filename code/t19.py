"""independent (cold-start) check of the steady-state misalignment (Sec. 5.2) with a small filter, N=64,
f_s=8 kHz, exponential sweep, time-invariant response: simulations started from w = h (c = 0, not from the model's
stationary distribution), run for 12000 periods, average over periods 3000-12000, 16 realizations, vs the exact
model (Lyapunov). Same setting as t17.py without the random walk."""
import numpy as np, json
from theory2 import steady
from sweeps import apa_run, pink_sweep
N = 64; fs = 8000; x = pink_sweep(N, fs); rng = np.random.default_rng(3)
h = rng.standard_normal(N) * np.exp(-np.arange(N) / 12); h /= np.linalg.norm(h)
SV2 = 1e-3; DELTA = 1e-4 * N; P = 12000; out = []
y = np.real(np.fft.ifft(np.fft.fft(x) * np.fft.fft(h)))
for M in [1, 2, 4]:
    for mu in [1.0, 0.5, 0.2, 0.08]:
        th = steady(x, N, M, mu, DELTA, SV2); vals = []
        for r in range(16):
            u = np.tile(x, P); d = np.tile(y, P) + np.sqrt(SV2) * np.random.default_rng(170 + r).standard_normal(N * P)
            w, tr = apa_run(u, d, N, M, mu, DELTA, h.copy(), h[None, :], N, 2 * N)
            vals.append(np.mean(tr[P // 4:]))
        mc = float(np.mean(vals)); out.append(dict(M=M, mu=mu, mc=mc, exact=float(th)))
        print(M, mu, 'mc %.3f exact %.3f diff %+.3f dB' % (10 * np.log10(mc), 10 * np.log10(th), 10 * np.log10(mc / th)), flush=True)
json.dump(out, open('t19.json', 'w'), indent=1)
