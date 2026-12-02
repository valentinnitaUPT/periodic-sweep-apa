import numpy as np, json
from core import ess
from scipy.linalg import toeplitz
fs=2000; f1=10; f2=100; T=4.0; N=100
h=np.zeros(N); h[[10,22,45,70]]=[0.9,0.5,-0.3,0.2]
x,_=ess(f1,f2,T,fs); z0=np.convolve(x,h); L=len(z0)
Xm=toeplitz(np.r_[x,np.zeros(L-len(x))],np.zeros(N)); pinv=np.linalg.pinv(Xm)
nfft=2**int(np.ceil(np.log2(2*len(x)+N))); X=np.fft.rfft(x,nfft)
Hinv=np.conj(X)/(np.abs(X)**2+1e-4*np.max(np.abs(X)**2))
m=lambda a:np.sum((h-a)**2)/np.sum(h**2)
out={}
for snr in [None,60,40]:
    ls=[];mf=[]
    for s in range(20):
        z=z0.copy()
        if snr is not None: z=z+np.sqrt(np.var(z0)*10**(-snr/10))*np.random.default_rng(s).standard_normal(L)
        ls.append(m(pinv@z)); mf.append(m(np.fft.irfft(np.fft.rfft(z,nfft)*Hinv,nfft)[:N]))
    out['inf' if snr is None else str(snr)]=dict(ls=float(10*np.log10(np.mean(ls))),mf=float(10*np.log10(np.mean(mf))))
print(out); json.dump(out,open('expA2.json','w'),indent=1)
