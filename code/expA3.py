"""v20: APA branch of the 2021 scheme, corrected. The regularized inverse filter is made linear-phase by a delay of
nfft/2 samples, and the filtered excitation r and filtered output y are used over the full circular length nfft, so
that y is exactly the periodic convolution of r with h when the signals are repeated (data reuse over P passes).
(expA.py sliced both signals to the sweep length, which cut the anti-causal half of the zero-phase pulse.)
Noiseless: 1 run; 60 and 40 dB SNR: 20 noise realizations, misalignment averaged (linear) per pass."""
import numpy as np, json, sys
from sweeps import apa_run
from core import ess
from scipy.linalg import toeplitz
fs=2000; f1=10; f2=100; T=4.0; N=100; M=4; P=int(sys.argv[1]) if len(sys.argv)>1 else 300; R=20
h=np.zeros(N); h[[10,22,45,70]]=[0.9,0.5,-0.3,0.2]
x,_=ess(f1,f2,T,fs); z0=np.convolve(x,h); L=len(z0)
nfft=2**int(np.ceil(np.log2(2*len(x)+N))); D=nfft//2
X=np.fft.rfft(x,nfft); k=np.arange(len(X))
Hinv=np.conj(X)/(np.abs(X)**2+1e-4*np.max(np.abs(X)**2))*np.exp(-2j*np.pi*k*D/nfft)
mf=lambda s: np.fft.irfft(np.fft.rfft(s,nfft)*Hinv,nfft)
r=mf(x); delta=1e-6*N*np.var(r)
print('model check ||y - r(*)h||/||y|| (dB):', 10*np.log10(np.sum((mf(z0)-np.real(np.fft.ifft(np.fft.fft(r)*np.fft.fft(h,nfft))))**2)/np.sum(mf(z0)**2)))
out={}
for snr in [None,60,40]:
    tr=[]
    for s in range(1 if snr is None else R):
        z=z0.copy()
        if snr is not None: z=z+np.sqrt(np.var(z0)*10**(-snr/10))*np.random.default_rng(100+s).standard_normal(L)
        y=mf(z)
        w,t=apa_run(np.tile(r,P),np.tile(y,P),N,M,1.0,delta,np.zeros(N),h[None,:],nfft)
        tr.append(t)
    tr=10*np.log10(np.mean(tr,0)); key='inf' if snr is None else str(snr)
    out[key]=dict(passes=tr.tolist(),realizations=1 if snr is None else R)
    print(key,'APA after 1,10,100,%d passes'%P,np.round(tr[[0,min(9,P-1),min(99,P-1),P-1]],1),flush=True)
json.dump(out,open('expA3.json','w'),indent=1)
