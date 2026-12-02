"""Noise term: exact (triangular correlation of overlapping windows), as in slidemodel.py.
Drift term: isotropic random walk of the taps, error evaluated uniformly within the hold interval; exact for any
periodic excitation, derived from the dual basis of the cyclic shifts:
  J_drift,k = gs [ (H-1)/2 + H rho^2/(1-rho^2) + sum_l varpi_{k,l} Delta_k(lH) ],
  Delta_k(L) = (N-1)/2 - Re sum_{d=1}^{N-1-L} (N-L-d) d R(d) e^{j w_k d} / (N |U(k)|^2)  (L < N),  (N-1)/2 otherwise,
with R(d) = sum_n x(n) x(n+d) the unnormalized cyclic autocorrelation (R(d) = N r(d) in the paper, Eq. (28)), varpi_{k,0}=(1-rho)/(1+rho), varpi_{k,l}=2(1-rho)rho^l/(1+rho) (Eq. (27)). For the perfect sweep
D_k = (N-1)/2. gs = N sigma_q^2, eps_k = N sv2/|U(k)|^2; MSD = N^-1 sum_k J_k."""
import numpy as np
from slidemodel import noise_factor
def Dtab(x, H):
    N = len(x); U2 = np.abs(np.fft.fft(x)) ** 2; r = np.real(np.fft.ifft(U2))       # r(d) = sum_n x(n) x(n+d)
    L = int(np.ceil(N / H)) + 1; d = np.arange(N); out = np.empty((L, N))
    for l in range(L):
        D = l * H
        if D >= N - 1: out[l] = (N - 1) / 2; continue
        wgt = np.where((d >= 1) & (d <= N - 1 - D), (N - D - d) * d, 0.0) * r
        S = np.real(np.fft.ifft(wgt)) * N                                            # sum_d wgt(d) e^{+j w_k d}
        out[l] = (N - 1) / 2 - S / (N * U2)
    return out
def weights(rho, L):
    rho = np.atleast_1d(rho)[:, None]; l = np.arange(L)[None, :]
    W = 2 * (1 - rho) * rho ** l / (1 + rho); W[:, 0] = ((1 - rho) / (1 + rho))[:, 0]
    W[:, -1] += (2 * (1 - rho) * rho ** L / ((1 + rho) * (1 - rho + 1e-300)))[:, 0]  # tail l>=L: D>=N, same value
    return W
def drift(rho, H, Dt):
    """drift factor for each rho (rows) and bin (cols)."""
    rho = np.atleast_1d(rho); W = weights(rho, Dt.shape[0])
    return (H - 1) / 2 + (H * rho ** 2 / (1 - rho ** 2))[:, None] + W @ Dt
GRID = np.r_[0.0, np.unique(np.clip(1 - np.geomspace(1e-4, 1, 600), 0, 0.9999))]
def opt_rho(eps, gs, H, Dt, N):
    """per-bin optimal forgetting on a fine grid; returns rho_k and J_k."""
    nf = np.array([noise_factor(r, N, H) for r in GRID])[:, None]
    J = eps[None, :] * nf + gs * drift(GRID, H, Dt)
    i = np.argmin(J, axis=0); return GRID[i], J[i, np.arange(J.shape[1])]
def msd(eps, gs, H, Dt, N, rho):
    nf = np.array([noise_factor(r, N, H) for r in rho])
    W = weights(rho, Dt.shape[0]); dr = (H - 1) / 2 + H * rho ** 2 / (1 - rho ** 2) + np.sum(W * Dt.T, axis=1)
    return float(np.mean(eps * nf + gs * dr))
