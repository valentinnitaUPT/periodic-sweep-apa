"""v18: Monte Carlo check of the steady-state tracking MSD (Fig. 3) started from the stationary distribution:
w(n0-1) = h(n0-1) - c with c = S^{-1} c~, c~ ~ N(0, P_cc) from the exact Lyapunov solution, so that the slow
modes of weakly excited bins need no burn-in. 4 realizations, 400 periods, first 20 discarded.
Writes expD4.json = expD3.json with 'mc' replaced and 'theory_at_mc' (exact model at the MC step sizes) added."""
import numpy as np, json
from multiprocessing import Pool
from common import *
from theory2 import system
from scipy.linalg import solve_discrete_lyapunov
from sweeps import apa_run, rw_output
SQ2 = SV2 / N ** 2; P = 400; DISC = 20; ES = N // 4; R = 4; N0 = 2 * N
CFG = [(s, M, mu) for s, M in [('perfect', 1), ('perfect', 4), ('pink', 1), ('pink', 2), ('pink', 4)] for mu in [1.0, 0.5, 0.2, 0.08]]
def mc(c):
    s, M, mu = c; x = SWEEPS[s]
    F, Gv, Gq = system(x, N, M, mu, DELTA)
    Pss = solve_discrete_lyapunov(F, SV2 * np.outer(Gv, Gv) + SQ2 * Gq @ Gq.T)
    th = float(np.trace(Pss[:N, :N]))
    L = np.linalg.cholesky(Pss[:N, :N] + 1e-15 * np.eye(N)); vals = []
    for r in range(R):
        u = np.tile(x, P); d, Hb = rw_output(u, H, SQ2, ES, 17 + r)
        d = d + np.sqrt(SV2) * np.random.default_rng(99 + r).standard_normal(len(u))
        ct = L @ np.random.default_rng(500 + r).standard_normal(N); cst = np.roll(ct, -1)      # c = S^{-1} c~
        w0 = Hb[N0 // ES - 1] - cst
        w, tr = apa_run(u, d, N, M, mu, DELTA, w0, Hb, ES, N0)
        k0 = N0 // ES + DISC * 4
        vals.append(np.mean((tr * np.sum(Hb ** 2, 1))[k0:]))
    return (s, M, mu, float(np.mean(vals)), th)
if __name__ == '__main__':
    with Pool(2) as p: S = p.map(mc, CFG)
    out = json.load(open('expD3.json'))
    out['mc'] = [[s, M, mu, v] for s, M, mu, v, th in S]; out['theory_at_mc'] = [[s, M, mu, th] for s, M, mu, v, th in S]
    json.dump(out, open('expD4.json', 'w'), indent=1)
    for s, M, mu, v, th in S: print(s, M, mu, 'mc %.2f exact %.2f diff %+.2f' % (10 * np.log10(v), 10 * np.log10(th), 10 * np.log10(v / th)))
