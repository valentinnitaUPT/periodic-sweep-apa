import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from theory2 import steady
from sweeps import pink_sweep
N=64; fs=8000; x=pink_sweep(N,fs); SV2=1e-3; SQ=SV2/N**2; DELTA=1e-4*N; mu=0.2
# brute force, original coordinates, M=1: c(n)=B_n(c(n-1)+q(n)) - k_n v(n)
Phi=np.eye(N); Qp=np.zeros((N,N))
for n in range(N):
    xn=np.array([x[(n-i)%N] for i in range(N)]); k=mu*xn/(xn@xn+DELTA); B=np.eye(N)-np.outer(k,xn)
    Qp=B@(Qp+SQ*np.eye(N))@B.T+SV2*np.outer(k,k); Phi=B@Phi
C=solve_discrete_lyapunov(Phi,Qp)
print('brute force (period end) %.3f dB'%(10*np.log10(np.trace(C))), 'theory2 %.3f dB'%(10*np.log10(steady(x,N,1,mu,DELTA,SV2,SQ))))
print('rho(Phi)',max(abs(np.linalg.eigvals(Phi))))
