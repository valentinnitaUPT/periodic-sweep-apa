import numpy as np
from numba import njit

def ess(f1, f2, T, fs):
    """Synchronized exponential sweep (Novak et al.)."""
    L = np.round(f1 * T / np.log(f2 / f1)) / f1
    Tn = L * np.log(f2 / f1)
    n = int(np.round(Tn * fs))
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f1 * L * (np.exp(t / L) - 1.0))
    return x, L

def ess_inverse_fd(x, nfft, fs, f1, f2, eps=1e-8):
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    Hinv = np.conj(X) / (np.abs(X) ** 2 + eps * np.max(np.abs(X) ** 2))
    return Hinv

def deconv(z, x, fs, f1, f2, eps=1e-8):
    """Regularized FD deconvolution of recording z by excitation x."""
    nfft = int(2 ** np.ceil(np.log2(len(z) + len(x))))
    Z = np.fft.rfft(z, nfft)
    Hinv = ess_inverse_fd(x, nfft, fs, f1, f2, eps)
    return np.fft.irfft(Z * Hinv, nfft)

def room_ir(N, fs, t60, rng, delay=8):
    n = np.arange(N)
    env = np.exp(-6.9078 * n / (t60 * fs))
    h = rng.standard_normal(N) * env
    h[:delay] = 0
    h[delay] += 3.0 * np.max(np.abs(h))
    return h / np.linalg.norm(h)

def misal(h, hh):
    return np.sum((h - hh) ** 2) / np.sum(h ** 2)

@njit(cache=True)
def apa(u, d, N, M, mu, delta, w0, h_true, step):
    """Regularized APA, direct-form with sliding data matrix.
    Returns final w and misalignment trajectory every `step` samples.
    h_true may be 2D (time-varying, rows = blocks of `step` samples) """
    L = len(u)
    w = w0.copy()
    A = np.zeros((M, N))     # rows: x(n), x(n-1),...
    e = np.zeros(M)
    dv = np.zeros(M)
    nout = L // step
    traj = np.zeros(nout)
    xv = np.zeros(N)
    hn = np.sum(h_true[0] ** 2)
    k = 0
    for n in range(L):
        # shift input vector
        for i in range(N - 1, 0, -1):
            xv[i] = xv[i - 1]
        xv[0] = u[n]
        for m in range(M - 1, 0, -1):
            A[m, :] = A[m - 1, :]
            dv[m] = dv[m - 1]
        A[0, :] = xv
        dv[0] = d[n]
        # error vector
        for m in range(M):
            s = 0.0
            for i in range(N):
                s += A[m, i] * w[i]
            e[m] = dv[m] - s
        G = A @ A.T
        for m in range(M):
            G[m, m] += delta
        g = np.linalg.solve(G, e)
        for i in range(N):
            s = 0.0
            for m in range(M):
                s += A[m, i] * g[m]
            w[i] += mu * s
        if (n + 1) % step == 0 and k < nout:
            ht = h_true[min(k, h_true.shape[0] - 1)]
            s = 0.0
            for i in range(N):
                s += (ht[i] - w[i]) ** 2
            traj[k] = s / np.sum(ht ** 2)
            k += 1
    return w, traj
