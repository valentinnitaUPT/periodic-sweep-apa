"""v20: Monte Carlo check of the steady-state misalignment (Fig. 1), replacing the MC part of expB2.py.
Updates start at n0 = 2N (all M regressors complete) from the stationary distribution w(n0-1) = h - c, c = S^{-1} c~,
c~ ~ N(0, P_cc) from the exact Lyapunov solution (no burn-in needed for slow modes, so pink M=1 with small steps is
now included); 4 realizations x 80 periods, first 10 discarded. Theory and table are copied from expB2.json."""
import numpy as np, json
from multiprocessing import Pool
from common import *
from theory2 import system
from scipy.linalg import solve_discrete_lyapunov
from sweeps import apa_run
MS = [1, 2, 4, 8]; MU_S = [1.0, 0.5, 0.25, 0.1]; P = 80; DISC = 10; R = 4; N0 = 2 * N
def mc(a):
    s, M, mu = a; x = SWEEPS[s]
    F, Gv, Gq = system(x, N, M, mu, DELTA)
    Pss = solve_discrete_lyapunov(F, SV2 * np.outer(Gv, Gv)); th = float(np.trace(Pss[:N, :N]))
    Lc = np.linalg.cholesky(Pss[:N, :N] + 1e-15 * np.eye(N)); vals = []
    for r in range(R):
        rng = np.random.default_rng(100000 * (s == 'pink') + 1000 * M + int(round(mu * 100)) + 7 * r)
        u = np.tile(x, P); d = np.tile(periodic_out(x, H), P) + np.sqrt(SV2) * rng.standard_normal(N * P)
        c = np.roll(Lc @ rng.standard_normal(N), -1)
        w, tr = apa_run(u, d, N, M, mu, DELTA, H - c, H[None, :], N, N0)
        vals.append(np.mean(tr[N0 // N + DISC:]))
    return (s, M, mu, float(np.mean(vals)), th)
if __name__ == '__main__':
    with Pool(2) as p: S = p.map(mc, [(s, M, mu) for s in SWEEPS for M in MS for mu in MU_S])
    out = json.load(open('expB2.json')); out['mc'] = [[s, M, mu, v] for s, M, mu, v, th in S]
    json.dump(out, open('expB3.json', 'w'), indent=1)
    for s, M, mu, v, th in S: print(s, M, mu, 'mc %.3f exact %.3f diff %+.3f' % (10*np.log10(v), 10*np.log10(th), 10*np.log10(v/th)))
