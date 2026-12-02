"""exact model with a circulant (frequency-shaped, non-isotropic) random-walk covariance Qc.
In the rotating frame the increment covariance S^-n Qc S^n equals Qc, so the model stays time-invariant with
sq2*Gq Gq^T replaced by Gq Qc Gq^T. Check against a brute-force covariance propagation in the original coordinates
(M=1, N=64, pink sweep, as t17e.py); a non-circulant diagonal Q is shown for contrast (model not applicable)."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from theory2 import system
from sweeps import pink_sweep
N=64; fs=8000; x=pink_sweep(N,fs); SV2=1e-3; DELTA=1e-4*N; mu=0.2
f=np.fft.fftfreq(N); p=SV2/N**2*(0.2+8*np.abs(f)/0.5)            # drift power growing with frequency
Qc=np.real(np.fft.ifft(np.fft.fft(np.eye(N),axis=0)*p[:,None],axis=0)); Qc=(Qc+Qc.T)/2
Qd=np.diag(SV2/N**2*np.linspace(0.2,8.2,N))                        # non-circulant (tap-dependent) for contrast
def brute(Q):
    Phi=np.eye(N); Qp=np.zeros((N,N))
    for n in range(N):
        xn=np.array([x[(n-i)%N] for i in range(N)]); k=mu*xn/(xn@xn+DELTA); B=np.eye(N)-np.outer(k,xn)
        Qp=B@(Qp+Q)@B.T+SV2*np.outer(k,k); Phi=B@Phi
    return np.trace(solve_discrete_lyapunov(Phi,Qp))
def model(Q):
    F,Gv,Gq=system(x,N,1,mu,DELTA); P=solve_discrete_lyapunov(F,SV2*np.outer(Gv,Gv)+Gq@Q@Gq.T); return np.trace(P[:N,:N])
db=lambda v:10*np.log10(v)
for name,Q in [('circulant',Qc),('diagonal (non-circulant)',Qd)]:
    b,m=brute(Q),model(Q); print(f'{name:26s} brute {db(b):.6f} dB  model {db(m):.6f} dB  diff {db(m/b):+.2e} dB')
