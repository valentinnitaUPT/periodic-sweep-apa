import numpy as np
from sweeps import apa_run, rw_output, pink_sweep
from numba import njit
N=64; fs=8000; x=pink_sweep(N,fs); SV2=1e-3; SQ=SV2/N**2; DELTA=1e-4*N; mu=0.2; P=12000
@njit(cache=True)
def direct(x,N,mu,delta,sq,sv,P,seed):
    np.random.seed(seed); c=np.zeros(N); acc=0.0; cnt=0
    for n in range(P*N):
        xn=np.empty(N)
        for i in range(N): xn[i]=x[(n-i)%N]
        nx=0.0
        for i in range(N): nx+=xn[i]*xn[i]
        for i in range(N): c[i]+=sq*np.random.randn()
        e=0.0
        for i in range(N): e+=xn[i]*c[i]
        e+=sv*np.random.randn()
        g=mu*e/(nx+delta)
        for i in range(N): c[i]-=g*xn[i]
        if (n+1)%N==0 and n>=(P//4)*N:
            s=0.0
            for i in range(N): s+=c[i]*c[i]
            acc+=s; cnt+=1
    return acc/cnt
v=[direct(x,N,mu,DELTA,np.sqrt(SQ),np.sqrt(SV2),P,s) for s in range(16)]
print('direct recursion: %.2f dB (16 runs, sd of runs %.2f dB)'%(10*np.log10(np.mean(v)),np.std(10*np.log10(v))))
