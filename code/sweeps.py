import numpy as np
from numba import njit

def perfect_sweep(N):
    """Real periodic sweep with constant DFT magnitude (perfect periodic ACF)."""
    k = np.arange(N // 2 + 1)
    phi = -2 * np.pi * k**2 / N          # group delay 2k: spans one period
    X = np.exp(1j * phi)
    X[0] = 1.0; X[-1] = np.real(np.exp(1j*phi[-1])) if N % 2 == 0 else X[-1]
    x = np.fft.irfft(X, N)
    return x / np.sqrt(np.mean(x ** 2))

def pink_sweep(N, fs, f1=20.0, f2=None, floor_db=-20.0):
    """Periodic exponential sweep: |X(k)| ~ 1/sqrt(f) in [f1,f2]; raised-cosine taper to
    floor_db (re. the magnitude at the band edge) towards DC and fs/2; group delay ~ log f."""
    if f2 is None: f2 = 0.95 * fs / 2
    k = np.arange(N // 2 + 1); f = k * fs / N
    fc = np.clip(f, f1, f2)
    mag = 1 / np.sqrt(fc)
    fl = 10 ** (floor_db / 20)
    lo = f < f1; hi = f > f2
    mag[lo] *= fl + (1 - fl) * 0.5 * (1 - np.cos(np.pi * f[lo] / f1))
    mag[hi] *= fl + (1 - fl) * 0.5 * (1 + np.cos(np.pi * (f[hi] - f2) / (fs / 2 - f2)))
    tau = N * np.log(fc / f1) / np.log(f2 / f1) * 0.95
    phi = -np.cumsum(tau) * 2 * np.pi / N
    X = mag * np.exp(1j * phi)
    X[0] = mag[0]; X[-1] = np.abs(X[-1])
    x = np.fft.irfft(X, N)
    return x / np.sqrt(np.mean(x ** 2))

@njit(cache=True)
def apa_run(u, d, N, M, mu, delta, w0, H, step, n0=0):
    """Regularized APA. u,d same length. H: array (nb, N) true responses per block of `step` samples.
    Returns w and misalignment per block (end of block)."""
    L = len(u)
    w = w0.copy()
    up = np.zeros(L + N + M)
    up[N + M - 1:N + M - 1 + L] = u           # zero history
    off = N + M - 1
    e = np.zeros(M); dv = np.zeros(M)
    nout = L // step
    traj = np.zeros(nout)
    G = np.zeros((M, M))
    k = 0
    for n in range(L):
        for m in range(M - 1, 0, -1):
            dv[m] = dv[m - 1]
        dv[0] = d[n]
        # errors e_m = d(n-m) - x(n-m)^T w
        for m in range(M):
            s = 0.0
            base = off + n - m
            for i in range(N):
                s += up[base - i] * w[i]
            e[m] = dv[m] - s
        for a in range(M):
            for b in range(a, M):
                s = 0.0
                ba = off + n - a; bb = off + n - b
                for i in range(N):
                    s += up[ba - i] * up[bb - i]
                G[a, b] = s; G[b, a] = s
            G[a, a] += delta
        g = np.linalg.solve(G, e)
        if n < n0:
            g[:] = 0.0
        for i in range(N):
            s = 0.0
            for m in range(M):
                s += up[off + n - m - i] * g[m]
            w[i] += mu * s
        if (n + 1) % step == 0:
            ht = H[min(k, H.shape[0] - 1)]
            s = 0.0; t = 0.0
            for i in range(N):
                s += (ht[i] - w[i]) ** 2; t += ht[i] ** 2
            traj[k] = s / t
            k += 1
    return w, traj

@njit(cache=True)
def rw_output(u, h0, sq2, step, seed):
    """d(n) = x(n)^T w0(n), w0 random walk with per-tap increment variance sq2.
    Returns d and H at the end of each block of `step` samples."""
    np.random.seed(seed)
    L = len(u); N = len(h0)
    w = h0.copy()
    d = np.zeros(L)
    H = np.zeros((L // step, N))
    sq = np.sqrt(sq2)
    k = 0
    for n in range(L):
        for i in range(N):
            w[i] += sq * np.random.randn()
        s = 0.0
        for i in range(N):
            if n - i >= 0:
                s += u[n - i] * w[i]
        d[n] = s
        if (n + 1) % step == 0:
            H[k] = w; k += 1
    return d, H

@njit(cache=True)
def apa_periodic(u, d, N, M, mu, Rinv, rr, w0, n0, Hg, gstep, estep, hn2):
    """APA for an N-periodic input (constant Gram). rr[k+M] = x(n)^T x(n-k) for |k|<=M.
    Errors of rows m>=1 are updated recursively (O(M^2)); cost ~ (M+1)N per sample.
    Misalignment vs. the time-varying true response (grid Hg every gstep samples, first N taps)
    is evaluated every estep samples."""
    L = len(u); w = w0.copy()
    y = np.zeros(M); yn = np.zeros(M); g = np.zeros(M); gp = np.zeros(M); e = np.zeros(M)
    nout = (L - n0) // estep; out = np.zeros(nout); k = 0
    for n in range(n0, L):
        if n == n0:
            for m in range(M):
                s = 0.0
                for i in range(N): s += u[n - m - i] * w[i]
                yn[m] = s
        else:
            s = 0.0
            for i in range(N): s += u[n - i] * w[i]
            yn[0] = s
            for m in range(1, M):
                s = y[m - 1]
                for l in range(M):
                    s += mu * rr[(m - 1 - l) + M] * gp[l]
                yn[m] = s
        for m in range(M): e[m] = d[n - m] - yn[m]
        for a in range(M):
            s = 0.0
            for b in range(M): s += Rinv[a, b] * e[b]
            g[a] = s
        for m in range(M):
            c = mu * g[m]
            for i in range(N): w[i] += c * u[n - m - i]
        for m in range(M): y[m] = yn[m]; gp[m] = g[m]
        if (n - n0 + 1) % estep == 0 and k < nout:
            t = n / gstep; j = int(t); f = t - j
            if j >= Hg.shape[0] - 1: j = Hg.shape[0] - 2; f = 1.0
            s = 0.0; q = 0.0
            for i in range(N):
                hv = (1 - f) * Hg[j, i] + f * Hg[j + 1, i]
                s += (hv - w[i]) ** 2; q += hv * hv
            out[k] = s / q; k += 1
    return w, out

@njit(cache=True)
def apa_periodic_snap(u, d, N, M, mu, Rinv, rr, w0, n0, snaps):
    """Same as apa_periodic, returns copies of w at the sample indices in `snaps` (sorted)."""
    L = len(u); w = w0.copy()
    y = np.zeros(M); yn = np.zeros(M); g = np.zeros(M); gp = np.zeros(M); e = np.zeros(M)
    W = np.zeros((len(snaps), N)); k = 0
    for n in range(n0, L):
        if n == n0:
            for m in range(M):
                s = 0.0
                for i in range(N): s += u[n - m - i] * w[i]
                yn[m] = s
        else:
            s = 0.0
            for i in range(N): s += u[n - i] * w[i]
            yn[0] = s
            for m in range(1, M):
                s = y[m - 1]
                for l in range(M):
                    s += mu * rr[(m - 1 - l) + M] * gp[l]
                yn[m] = s
        for m in range(M): e[m] = d[n - m] - yn[m]
        for a in range(M):
            s = 0.0
            for b in range(M): s += Rinv[a, b] * e[b]
            g[a] = s
        for m in range(M):
            c = mu * g[m]
            for i in range(N): w[i] += c * u[n - m - i]
        for m in range(M): y[m] = yn[m]; gp[m] = g[m]
        while k < len(snaps) and snaps[k] == n:
            W[k] = w; k += 1
    return W
