"""exact bias of the 'marginal' stationary start used in expB3/expD4. In the simulations the coefficient error
c~(n0-1) is drawn from its stationary marginal Pi_cc, independently of the noise and increment memories (which are the
actual simulated samples), so the initial covariance differs from Pi only by the missing cross blocks Pi_c,mem. The
deviation propagates as Delta <- F Delta F^T; we report the relative bias of the averaged MSD over the averaging
window of each simulation (period ends), 10*log10(1 + mean tr Delta_k / tr Pi_cc)."""
import numpy as np, json
from common import *
from theory2 import system
from scipy.linalg import solve_discrete_lyapunov
# windows: expB3 averages tr[12:80] (period ends 11..78 after n0-1); expD4 quarter-period instants 81..1592
def bias(s, M, mu, sq2, k0, k1, step):
    """average over the evaluation instants k0..k1 (in units of `step` samples after n0-1)"""
    F, Gv, Gq = system(SWEEPS[s], N, M, mu, DELTA)
    P = solve_discrete_lyapunov(F, SV2 * np.outer(Gv, Gv) + sq2 * Gq @ Gq.T)
    r = F.shape[0] - N
    if r == 0: return 0.0
    A = np.zeros((F.shape[0], r)); A[:N] = P[:N, N:]          # Delta0 = -(A B^T + B A^T), low rank
    B = np.zeros((F.shape[0], r)); B[N:] = np.eye(r)
    FS = np.linalg.matrix_power(F, step); tr = []
    for k in range(1, k1 + 1):
        A = FS @ A; B = FS @ B
        if k >= k0: tr.append(-2 * np.sum(A[:N] * B[:N]))
    return 10 * np.log10(1 + np.mean(tr) / np.trace(P[:N, :N]))
out = {}
for s in SWEEPS:
    for M in [2, 4, 8]:
        for mu in [1.0, 0.5, 0.25, 0.1]:
            b = bias(s, M, mu, 0.0, 11, 78, N); out[f'B|{s}|{M}|{mu}'] = b; print('Fig1', s, M, mu, '%+.4f dB' % b, flush=True)
SQ2 = SV2 / N ** 2
for s, M in [('perfect', 4), ('pink', 2), ('pink', 4)]:
    for mu in [1.0, 0.5, 0.2, 0.08]:
        b = bias(s, M, mu, SQ2, 81, 1592, N // 4); out[f'D|{s}|{M}|{mu}'] = b; print('Fig3', s, M, mu, '%+.4f dB' % b, flush=True)
json.dump(out, open('t18_bias.json', 'w'), indent=1)
print('max |bias| %.2e dB' % max(abs(v) for v in out.values()))
