"""in-band (20 Hz-3.8 kHz) MSD of the sliding cyclic deconvolution (H=N/4) from the exact model (slidemodel2);
adaptive values unchanged (t13.json)."""
import numpy as np, json
from common import *
from slidemodel import noise_factor
from slidemodel2 import Dtab, opt_rho, weights
SQ2=SV2/N**2; db=lambda v:10*np.log10(v)
f=np.fft.fftfreq(N,1/fs); inb=(np.abs(f)>=20)&(np.abs(f)<=3800); Hk=np.abs(np.fft.fft(H))**2
out=json.load(open('t13.json'))
for s in ['perfect','pink']:
    x=SWEEPS[s]; eps=SV2*N/np.abs(np.fft.fft(x))**2; gs=N*SQ2; hop=N//4; Dt=Dtab(x,hop)
    rho,Jk=opt_rho(eps,gs,hop,Dt,N)
    out[f'{s}_slide']=dict(full=float(db(Jk.sum()/Hk.sum())),inband=float(db(Jk[inb].sum()/Hk[inb].sum())))
    print(s,out[f'{s}_slide'], {k:v for k,v in out.items() if k.startswith(s)})
json.dump(out,open('t13b.json','w'),indent=1)
