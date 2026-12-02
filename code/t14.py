"""Drift part of the sliding cyclic deconvolution (no noise), isotropic random walk, evaluation at every sample.
Compares simulation with the window-average model (slidemodel.drift_term) and with the per-direction expression
  D(rho,H) = (H-1)/2 + (N-1)/2 + H (2 rho + rho^2)/(1 - rho^2),
which is exact for the perfect sweep (orthogonal regressors). Quantity: MSD / (N sigma_q^2)."""
import numpy as np, json
from slidemodel import drift_term
from sweeps import perfect_sweep, pink_sweep
def sim(x, H, rho, P=400, disc=60, seed=1):
    N = len(x); rng = np.random.default_rng(seed); L = N * P
    u = np.tile(x, P); h = rng.standard_normal(N) * 0.0; acc = 0.0; cnt = 0
    # regressor matrix rows: x(n) = [u(n), u(n-1), ..., u(n-N+1)]
    d = np.zeros(L); hist = np.zeros((L, N)) if False else None
    Hs = np.zeros((L, N)); 
    for n in range(L):
        h = h + rng.standard_normal(N); Hs[n] = h
        if n >= N - 1: d[n] = u[n - N + 1:n + 1][::-1] @ h
    Hh = None; w = None
    for n in range(N - 1, L):
        if (n - (N - 1)) % H == 0:
            Y = np.fft.fft(d[n - N + 1:n + 1]) / np.fft.fft(u[n - N + 1:n + 1])
            Hh = Y if Hh is None else rho * Hh + (1 - rho) * Y
            w = np.real(np.fft.ifft(Hh))
        if n >= disc * N:
            acc += np.sum((Hs[n] - w) ** 2); cnt += 1
    return acc / cnt / N
def new(N, H, rho): return (H - 1) / 2 + (N - 1) / 2 + H * (2 * rho + rho ** 2) / (1 - rho ** 2)
N = 64; out = {}
for name, x in [('perfect', perfect_sweep(N)), ('exp', pink_sweep(N, 8000, f1=125.0))]:
    x = x / np.sqrt(np.mean(x ** 2))
    for H, rho in [(1, 0.0), (1, 0.9), (N // 4, 0.0), (N // 4, 0.5), (N // 16, 0.8), (N, 0.3)]:
        s = sim(x, H, rho); o = drift_term(rho, N, H); nw = new(N, H, rho)
        out[f'{name}_H{H}_rho{rho}'] = dict(sim=s, old=o, new=nw, old_dB=10*np.log10(o/s), new_dB=10*np.log10(nw/s))
        print(name, H, rho, 'sim %.2f old %.2f (%+.2f dB) new %.2f (%+.2f dB)' % (s, o, 10*np.log10(o/s), nw, 10*np.log10(nw/s)), flush=True)
json.dump(out, open('t14.json', 'w'), indent=1)
