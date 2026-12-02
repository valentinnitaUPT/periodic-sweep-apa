"""Distribution of the error of Eq. (23) over random periodic excitations: 500 spectra per colouring
level (log-normal magnitude, sigma = 0.8 and 1.5), N = 32, M = 2, 3, 5; also the spectral dynamic range."""
import numpy as np, json
from scipy.linalg import solve_toeplitz
from theory2 import steady
def cf(x,M,N,sv2):
    r=np.real(np.fft.ifft(np.abs(np.fft.fft(x))**2))/N
    a=solve_toeplitz(r[:M-1],r[1:M]); se=r[0]-a@r[1:M]
    return sv2*(1+a@a)/se
N=32; out={}
for sig in [0.8,1.5]:
    rng=np.random.default_rng(int(sig*100)+7); res={M:[] for M in [2,3,5]}; dr=[]
    for trial in range(500):
        mag=np.exp(rng.standard_normal(N//2+1)*sig); ph=rng.uniform(0,2*np.pi,N//2+1); ph[0]=0; ph[-1]=0
        x=np.fft.irfft(mag*np.exp(1j*ph),N); x/=np.sqrt(np.mean(x**2)); P=np.abs(np.fft.fft(x))**2
        dr.append(10*np.log10(P.max()/P.min()))
        for M in res:
            J=steady(x,N,M,1.0,1e-10,1.0); res[M].append(abs(10*np.log10(J/cf(x,M,N,1.0))))
    a=np.concatenate([res[M] for M in res])
    out[str(sig)]=dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),max=float(a.max()),
        perM={M:dict(median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(np.max(v))) for M,v in res.items()},
        dyn_range_median_dB=float(np.median(dr)))
    print(sig,out[str(sig)],flush=True)
json.dump(out,open('t6c.json','w'),indent=1)
