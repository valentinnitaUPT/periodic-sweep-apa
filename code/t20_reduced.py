"""check of the N x N steady-state equation (eq:lyapN) against the augmented-state Lyapunov equation (eq:lyap),
and of the general-N binary-exponentiation transient against the period-doubling version (N = 64, N = 48)."""
import numpy as np, json
from theory2 import steady, steady_reduced, transient
from theory2 import system
from sweeps import pink_sweep, perfect_sweep
out = []
for N in [64]:
    for name, u in [('exp', pink_sweep(N, 8000)), ('perfect', perfect_sweep(N))]:
        u = u / np.sqrt(np.mean(u ** 2))
        for M, mu in [(1, 0.5), (2, 0.7), (3, 1.0), (4, 0.3), (6, 0.5), (8, 0.3)]:
            for sq2 in [0.0, 3e-3 / N ** 2]:
                a = steady(u, N, M, mu, 1e-4 * N, 1e-3, sq2); b = steady_reduced(u, N, M, mu, 1e-4 * N, 1e-3, sq2)
                out.append(dict(sweep=name, M=M, mu=mu, sq2=sq2, full=a, reduced=b, rel=abs(a - b) / a))
                print(name, M, mu, sq2 > 0, '%.10f %.10f rel %.1e' % (a, b, abs(a - b) / a))
def transient_v20(u, N, M, mu, delta, sv2, h, nper):
    """period-doubling version (N = 2^m), as in v20"""
    F, Gv, Gq = system(u, N, M, mu, delta); Q = sv2 * np.outer(Gv, Gv); Phi = F.copy(); Qp = Q.copy(); s = 1
    while s < N: Qp = Qp + Phi @ Qp @ Phi.T; Phi = Phi @ Phi; s *= 2
    D = F.shape[0]; P = np.zeros((D, D)); P[:N, :N] = np.outer(np.roll(h, 1), np.roll(h, 1))
    if M > 1: P[N:N + M - 1, N:N + M - 1] = sv2 * np.eye(M - 1)
    out = []
    for k in range(nper): P = Phi @ P @ Phi.T + Qp; out.append(np.trace(P[:N, :N]) / np.sum(h ** 2))
    return np.array(out)
h = np.random.default_rng(1).standard_normal(64) * np.exp(-np.arange(64) / 10); u = pink_sweep(64, 8000)
d = np.max(np.abs(transient(u, 64, 4, 0.5, 6.4e-3, 1e-3, h, 20) / transient_v20(u, 64, 4, 0.5, 6.4e-3, 1e-3, h, 20) - 1))
print('transient, N=64: max rel. difference to doubling %.1e' % d)
u48 = pink_sweep(48, 8000); h48 = h[:48]
print('transient, N=48 (not a power of two): first periods', np.round(10 * np.log10(transient(u48, 48, 2, 0.5, 4.8e-3, 1e-3, h48, 5)), 2))
print('max rel. difference reduced vs full: %.1e' % max(o['rel'] for o in out))
json.dump(dict(steady=out, transient_rel=d), open('t20_reduced.json', 'w'), indent=1)
