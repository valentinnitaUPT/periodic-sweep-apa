"""48 kHz study: image-source room (Sabine 0.4 s for the wall absorption; 0.53 s from the energy decay curve with air absorption), temperature drift, pink background noise."""
import numpy as np, pyroomacoustics as pra
from numba import njit, prange
fs = 48000; N = 32768; LH = 49152           # filter/period 683 ms; true RIR 1024 ms
DIM = [6.0, 4.5, 3.0]; T60 = 0.4
def c_of(T): return 331.3 + 0.606 * T

def images():
    e_abs, _ = pra.inverse_sabine(T60, DIM)
    room = pra.ShoeBox(DIM, fs=fs, materials=pra.Material(e_abs), max_order=60, air_absorption=False)
    room.add_source([1.3, 1.7, 1.4]); room.add_microphone([4.6, 2.9, 1.2])
    room.image_source_model()
    s = room.sources[0]
    dist = np.linalg.norm(s.images - np.array([[4.6], [2.9], [1.2]]), axis=0)
    amp = s.damping[0] / (4 * np.pi * dist)
    return dist, amp

@njit(cache=True)
def synth(dist, amp, c, L, fs, hw):
    h = np.zeros(L)
    for i in range(len(dist)):
        t = dist[i] / c * fs
        n0 = int(np.floor(t))
        if n0 - hw < 0 or n0 + hw + 1 >= L: continue
        for k in range(n0 - hw, n0 + hw + 1):
            x = k - t
            w = 0.5 * (1 + np.cos(np.pi * x / (hw + 1)))
            h[k] += amp[i] * w * (np.sinc(x) if False else (1.0 if x == 0 else np.sin(np.pi * x) / (np.pi * x)))
    return h

@njit(cache=True, parallel=True)
def tv_conv(u, Hg, step):
    """y(n) = sum_i h_n(i) u(n-i), h_n linearly interpolated from grid Hg (rows every `step` samples)."""
    L = len(u); LHh = Hg.shape[1]; y = np.zeros(L)
    for n in prange(L):
        g = n / step; j = int(g); f = g - j
        if j >= Hg.shape[0] - 1: j = Hg.shape[0] - 2; f = 1.0
        s = 0.0
        for i in range(min(LHh, n + 1)):
            s += ((1 - f) * Hg[j, i] + f * Hg[j + 1, i]) * u[n - i]
        y[n] = s
    return y

def pink_noise(L, rng, fmin=20.0):
    X = np.fft.rfft(rng.standard_normal(L)); f = np.fft.rfftfreq(L, 1 / fs)
    X /= np.sqrt(np.maximum(f, fmin)); X[0] = 0
    v = np.fft.irfft(X, L); return v / np.std(v)
