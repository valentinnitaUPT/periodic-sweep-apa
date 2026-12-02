"""Per-bin model of the sliding cyclic deconvolution with exponential smoothing.
Noise term exact (triangular correlation of overlapping windows); drift term: random walk,
window-average approximation, evaluation uniformly within the hold interval."""
import numpy as np
from scipy.optimize import minimize_scalar
def m_min(D, N):
    """E[min(U1, D+U2)], U1,U2 iid uniform on {0..N-1}: sum_k P(U1>=k) P(D+U2>=k)."""
    k = np.arange(1, N)
    return float(np.sum((N - k) / N * np.minimum(1.0, (N + D - k) / N)))
_mcache = {}
def mtab(N, H):
    key = (N, H)
    if key not in _mcache:
        L = int(np.ceil(N / H)) + 1
        _mcache[key] = np.array([m_min(l * H, N) for l in range(L)])
    return _mcache[key]
def noise_factor(rho, N, H):
    L = int(np.ceil(N / H)); l = np.arange(1, L); c = np.maximum(0, 1 - l * H / N)
    return (1 - rho) / (1 + rho) * (1 + 2 * np.sum(c * rho ** l))
def drift_term(rho, N, H):
    mt = mtab(N, H); L = len(mt)
    W = np.r_[(1 - rho) / (1 + rho), 2 * (1 - rho) * rho ** np.arange(1, L) / (1 + rho)]
    tail = 2 * (1 - rho) * np.sum(rho ** np.arange(L, 4000)) / (1 + rho) * (N - 1) / 2 if rho > 0 else 0.0
    return (H - 1) / 2 + H * rho ** 2 / (1 - rho ** 2) + np.sum(W * mt) + tail
def J_bin(rho, eps, gs, N, H):
    return eps * noise_factor(rho, N, H) + gs * drift_term(rho, N, H)
def opt_rho(eps, gs, N, H):
    r = minimize_scalar(lambda r: J_bin(r, eps, gs, N, H), bounds=(0, 0.99999), method='bounded')
    return r.x, r.fun
def msd(eps_k, gs, N, H, rho_k):
    return np.mean([J_bin(r, e, gs, N, H) for r, e in zip(rho_k, eps_k)])

def rho_table(N, H, n=400):
    """optimal per-bin forgetting as a function of r = gs/eps (J/eps depends only on r)."""
    lr = np.linspace(-14, 2, n); ro = np.array([opt_rho(1.0, 10 ** v, N, H)[0] for v in lr])
    return lr, ro
def rho_bins(eps, gs, tab):
    lr, ro = tab; return np.interp(np.log10(gs / eps), lr, ro)
