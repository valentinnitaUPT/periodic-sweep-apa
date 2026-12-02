# exact sliding-deconvolution model (slidemodel2) vs simulation, evaluation at every sample, 4 realizations
import numpy as np, json
from numba import njit
from common import *; from sweeps import rw_output
from slidemodel2 import Dtab, opt_rho, msd
SQ2=SV2/N**2; P=300; DISC=100
@njit(cache=True)
def rw_eval(L, h0, sq2, seed, et, EH, start):
    np.random.seed(seed); N=len(h0); w=h0.copy(); sq=np.sqrt(sq2)
    k=-1; acc=0.0; cnt=0
    for n in range(L):
        for i in range(N): w[i]+=sq*np.random.randn()
        while k+1<len(et) and et[k+1]<=n: k+=1
        if n>=start and k>=0:
            s=0.0
            for i in range(N): s+=(w[i]-EH[k,i])**2
            acc+=s; cnt+=1
    return acc/cnt
out={}
for s in ['perfect','pink']:
    x=SWEEPS[s]; U=np.fft.fft(x); eps=SV2*N/np.abs(U)**2; gs=N*SQ2
    for hop in [N//4,N//16]:
        Dt=Dtab(x,hop); rho,_=opt_rho(eps,gs,hop,Dt,N); J=msd(eps,gs,hop,Dt,N,rho)
        vals=[];vals_upd=[]
        for r in range(4):
            u=np.tile(x,P); d,_=rw_output(u,H,SQ2,N*P,17+r); d=d+np.sqrt(SV2)*np.random.default_rng(99+r).standard_normal(len(u))
            Hh=np.fft.fft(H); et=[]; EH=[]
            for n in range(N-1+hop,len(u),hop):
                Y=np.fft.fft(d[n-N+1:n+1])/np.fft.fft(u[n-N+1:n+1]); Hh=rho*Hh+(1-rho)*Y
                et.append(n); EH.append(np.real(np.fft.ifft(Hh)))
            et=np.array(et); EH=np.array(EH)
            vals.append(rw_eval(len(u),H,SQ2,17+r,et,EH,DISC*N))
            # evaluation only at update instants (freshest), for comparison
            vals_upd.append(rw_eval(len(u),H,SQ2,17+r,et,EH,DISC*N) if False else np.nan)
        out[f'{s}_{hop}']=dict(model=float(10*np.log10(J)),mc_all=float(10*np.log10(np.mean(vals))))
        print(s,hop,out[f'{s}_{hop}'],flush=True)
json.dump(out,open('t12b.json','w'),indent=1)
