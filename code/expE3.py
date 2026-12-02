# Loudspeaker nonlinearity, corrected: distortion generated at 4x oversampling (no aliasing),
# odd-order bias referred to the best linear approximation (BLA), periodic exponential sweep
# with post-windowing and with a period of 4N.
import numpy as np, json
from common import *; from core import ess
from sweeps import pink_sweep
from scipy.signal import resample_poly
OS=4
rng=np.random.default_rng(5)
g2=np.exp(-np.arange(16)/3.0)*rng.standard_normal(16); g2-=g2.mean(); g2/=np.linalg.norm(g2)
g3=np.exp(-np.arange(16)/3.0)*rng.standard_normal(16); g3-=g3.mean(); g3/=np.linalg.norm(g3)
def powk(x,k,periodic):
    if periodic:
        X=np.fft.rfft(x); L=len(x); Xu=np.zeros(L*OS//2+1,complex); Xu[:len(X)]=X*OS
        if L%2==0: Xu[len(X)-1]*=0.5          # v18: split the Nyquist bin (interior bin after upsampling)
        xu=np.fft.irfft(Xu,L*OS); Y=np.fft.rfft(xu**k)[:len(X)]/OS
        if L%2==0: Y[-1]=2.0*Y[-1].real       # v18: fold both halves back into the Nyquist bin
        return np.fft.irfft(Y,L)
    xu=resample_poly(x,OS,1); return resample_poly(xu**k,1,OS)[:len(x)]
def conv(s,g,periodic):
    return np.real(np.fft.ifft(np.fft.fft(s)*np.fft.fft(g,len(s)))) if periodic else np.convolve(s,g)[:len(s)]
def nl_parts(x,periodic):
    return conv(powk(x,2,periodic),g2,periodic), conv(powk(x,3,periodic),g3,periodic)
def level(x,p2,p3,a2,a3): return 10*np.log10(np.var(a2*p2+a3*p3)/np.var(x))
def solve(x,p2,p3,D,mode):
    lo,hi=1e-7,10.0
    for _ in range(80):
        a=np.sqrt(lo*hi); a2,a3=(a,0) if mode=='even' else (0,a)
        if level(x,p2,p3,a2,a3)>D: hi=a
        else: lo=a
    return (a,0.0) if mode=='even' else (0.0,a)
def bla(x,p3,a3,hfull):
    kap=np.sum(powk(x,3,True)*x)/np.sum(x*x) if len(x)<=4*N else np.sum(powk(x,3,False)*x)/np.sum(x*x)
    return hfull + a3*kap*conv(hfull,g3,True), kap    # v18: cyclic, as in the generation
levels=[-50,-40,-30,-20]
H4=np.zeros(4*N); H4[:N]=H
out={'levels':levels}
f1,f2=20.0,3800.0
xl,Lr=ess(f1,f2,2.0,fs); xl=xl/np.sqrt(np.mean(xl**2))
nfft=2**int(np.ceil(np.log2(len(xl)+N+4096)))
Xl=np.fft.rfft(xl,nfft); Hinv=np.conj(Xl)/(np.abs(Xl)**2+1e-6*np.max(np.abs(Xl)**2))
zlin=np.convolve(xl,H); hh=np.fft.irfft(np.fft.rfft(zlin,nfft)*Hinv,nfft)[:N]
out['ess_floor']=float(np.sum((H-hh)**2))
Delta2=int(round(0.95*N*np.log(2)/np.log(0.95*fs/2/20.0)))
out['Delta2']=Delta2
cases={'perfect':(SWEEPS['perfect'],1),'pink':(SWEEPS['pink'],1),'pink4N':(pink_sweep(4*N,fs),4)}
for mode in ['even','odd']:
    for name,(x,per) in cases.items():
        p2,p3=nl_parts(x,True); r=[]; rw=[]
        hfull=H4[:per*N] if per>1 else H.copy()
        for D in levels:
            a2,a3=solve(x,p2,p3,D,mode)
            xd=x+a2*p2+a3*p3; y=np.real(np.fft.ifft(np.fft.fft(xd)*np.fft.fft(hfull,len(x))))
            hh=np.real(np.fft.ifft(np.fft.fft(y)/np.fft.fft(x)))[:N]
            ref=bla(x,p3,a3,H)[0] if mode=='odd' else H
            r.append(float(np.sum((ref-hh)**2)/np.sum(ref**2)))
            if name=='pink':
                hw=hh.copy(); hw[N-Delta2-16:]=0; refw=ref.copy()
                rw.append(float(np.sum((refw-hw)**2)/np.sum(refw**2)))
        out[f'{mode}_{name}']=r
        if name=='pink': out[f'{mode}_pink_windowed']=rw
    p2,p3=nl_parts(xl,False); r=[]
    for D in levels:
        a2,a3=solve(xl,p2,p3,D,mode)
        z=np.convolve(xl+a2*p2+a3*p3,H); hh=np.fft.irfft(np.fft.rfft(z,nfft)*Hinv,nfft)[:N]
        if mode=='odd':
            kap=np.sum(powk(xl,3,False)*xl)/np.sum(xl*xl); ref=H+a3*kap*np.convolve(g3,H)[:N]
        else: ref=H
        r.append(float(np.sum((ref-hh)**2)/np.sum(ref**2)))
    out[f'{mode}_long_ess']=r
# truncation loss of the window alone (no distortion)
hw=H.copy(); hw[N-Delta2-16:]=0; out['window_loss']=float(np.sum((H-hw)**2))
json.dump(out,open('expE3.json','w'),indent=1)
for k,v in out.items():
    if isinstance(v,list) and k!='levels': print(k,np.round(10*np.log10(v),1))
print('floor',10*np.log10(out['ess_floor']),'Delta2',Delta2,'window loss',10*np.log10(out['window_loss']))
