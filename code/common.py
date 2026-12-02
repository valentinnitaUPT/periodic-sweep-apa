import numpy as np
from sweeps import perfect_sweep, pink_sweep
fs=8000; N=1024; T60=0.1; SNR=30.0
def room():
    rng=np.random.default_rng(2026); n=np.arange(N)
    h=rng.standard_normal(N)*np.exp(-6.9078*n/(T60*fs)); h[:6]=0; h[6]+=2.5*np.max(np.abs(h))
    return h/np.linalg.norm(h)
H=room()
SWEEPS={"perfect":perfect_sweep(N),"pink":pink_sweep(N,fs)}
SV2=10**(-SNR/10)        # sigma_x^2=1, ||h||=1 -> sigma_v^2/sigma_x^2
DELTA=1e-4*N
def periodic_out(x,h): return np.real(np.fft.ifft(np.fft.fft(x)*np.fft.fft(h)))
